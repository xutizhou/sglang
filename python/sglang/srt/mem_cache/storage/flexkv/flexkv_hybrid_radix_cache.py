"""FlexKV adapter for SGLang's component-based hybrid radix cache."""

from __future__ import annotations

import logging
import os
import threading
from array import array
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Sequence

import torch
from flexkv.integration.sglang.connector import (
    FlexKVConnector,
    FlexKVHostReleaseShim,
)

from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator.hisparse import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    CacheRequestHandle,
    DecLockRefParams,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    InitLoadBackParams,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
    FlexKVCacheLifecycleMixin,
    _namespace_kwargs,
    _request_key,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


@dataclass
class _LoadMarker:
    device_length: int


@dataclass
class _LookupMemo:
    """A request's last FlexKV lookup: reused while its key and device prefix stay the same."""

    token_count: int
    device_length: int
    hit_length: int


@dataclass
class _StoreRequest:
    store_key: str
    sglang_req_id: str
    token_ids: list[int]
    kv_indices: torch.Tensor
    namespace: Optional[list[str]] = None


class FlexKVHybridRadixCache(FlexKVCacheLifecycleMixin, BasePrefixCache):
    """Compose FlexKV I/O with an existing hybrid radix implementation.

    The inner cache remains the sole owner of radix/SWA bookkeeping. FlexKV
    only restores request-owned slots (``load_back_is_cache_owned`` is False);
    the request's ``checkpoint`` then inserts those slots with the same
    component semantics as fresh prefill, and ``release_kv_cache`` frees the
    ones it does not insert.
    """

    # FlexKV mounts one SWA slot per radix node, so a turn contributes a single
    # snapshot at its end. A later request whose prefix stops mid-turn finds no
    # SWA there, and a full-KV hit without one is dropped whole. Storing every N
    # pages of prefill puts snapshots on a grid instead; 0 keeps turn-end only.
    # Declared here so __getattr__ never forwards it to the inner cache.
    _swa_grid_tokens: int = 0

    def __init__(
        self,
        *,
        params: CacheInitParams,
        inner_cache: BasePrefixCache,
        model_config: Optional[ModelConfig],
        server_args: ServerArgs,
        tp_rank: int,
        dp_rank: Optional[int],
        pp_rank: int,
        attn_cp_rank: int,
        tp_group: Any = None,
        pp_group: Any = None,
        attn_tp_group: Any = None,
        attn_cp_group: Any = None,
    ) -> None:
        self._inner_cache = inner_cache
        self.req_to_token_pool = inner_cache.req_to_token_pool
        self.token_to_kv_pool_allocator = inner_cache.token_to_kv_pool_allocator
        self.page_size = inner_cache.page_size
        self.disable = inner_cache.disable
        self.device = inner_cache.device

        kvcache = self.token_to_kv_pool_allocator.get_kvcache()
        if isinstance(
            self.token_to_kv_pool_allocator,
            DeepSeekV4HiSparseTokenToKVPoolAllocator,
        ):
            raise NotImplementedError(
                "FlexKV does not support the independent DSv4 HiSparse "
                "device-page mapping yet"
            )
        self.flexkv_connector = FlexKVConnector(
            sgl_model_config=model_config,
            server_args=server_args,
            page_size=self.page_size,
            kvcache=kvcache,
            tp_rank=tp_rank,
            dp_rank=dp_rank,
            pp_rank=pp_rank,
            attn_cp_rank=attn_cp_rank,
            pp_group=pp_group,
            attn_tp_group=attn_tp_group if attn_tp_group is not None else tp_group,
            attn_cp_group=attn_cp_group,
        )
        if self.flexkv_connector.enable_layerwise:
            self.flexkv_connector.register_layer_transfer_counter(kvcache)

        # Same hook HiCache uses: scheduler.release_host_resources → destroy().
        self.token_to_kv_pool_host = FlexKVHostReleaseShim(self.flexkv_connector)

        self._load_markers: dict[str, _LoadMarker] = {}
        # Priority scheduling rematches every waiting request on every pass; each FlexKV
        # lookup is a leader query plus a cross-rank scatter. A request is looked up again
        # only when its page-aligned key or device prefix changed, or its held hit was released.
        self.__dict__["_lookup_memos"] = {}
        self._init_restore_state()
        self._inflight_store_nodes: dict[str, tuple[Any, DecLockRefParams]] = {}
        self._store_generation = 0
        self._profile_store_stages = os.getenv(
            "FLEXKV_PROFILE_STORE_STAGES", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        # SWA requires GPU-side FULL-to-SWA translation in the connector.
        # Deferred leader-only CPU mappings are supported only by the ordinary
        # adapter; keep this path synchronous until SWA has a sideband protocol.
        self._node_lock = threading.Lock()

        self._swa_grid_tokens = envs.SGLANG_FLEXKV_SWA_GRID_PAGES.get() * self.page_size

    def reset(self) -> None:
        # FlexKV still owns references to GPU source/destination slots while an
        # asynchronous store or layerwise load is in flight. Drain those tasks
        # before the inner cache releases the slots.
        self.flexkv_connector.reset()
        self._free_uncommitted_restores()
        self._inner_cache.reset()
        self._load_markers.clear()
        self._memos().clear()
        with self._node_lock:
            self._inflight_store_nodes.clear()

    def release_host_resources(self) -> None:
        self.token_to_kv_pool_host.destroy()
        # BasePrefixCache defines this hook, so __getattr__ never forwards it.
        self._inner_cache.release_host_resources()

    def shutdown(self) -> None:
        # Legacy alias; graceful exit goes through release_host_resources().
        self.release_host_resources()

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        if params.req is not None and self.has_uncommitted_restore(params.req):
            raise RuntimeError(
                f"FlexKV prefix rematch before restore commit: rid={_request_key(params.req.cache_request_handle)}"
            )
        result = self._inner_cache.match_prefix(params)
        if params.req is None:
            return result
        handle = params.req.cache_request_handle
        rid = _request_key(handle)
        if self.disable:
            self._forget_lookup(handle)
            return result

        key = params.key.page_aligned(self.page_size)
        namespace_kwargs = _namespace_kwargs(
            self.flexkv_connector, key.extra_key, key.cache_salt
        )
        if namespace_kwargs is None:
            self._forget_lookup(handle)
            return result
        token_ids = key.raw_token_ids()
        device_length = result.device_prefix_len
        if not token_ids or device_length >= len(token_ids):
            self._forget_lookup(handle)
            return result

        # Every rank decides from the same key, device prefix and marker state, so all
        # of them either skip the lookup or enter its scatter together.
        memo = self._memos().get(rid)
        if (
            memo is not None
            and memo.token_count == len(token_ids)
            and memo.device_length == device_length
        ):
            if memo.hit_length <= 0:
                return result
            marker = self._load_markers.get(rid)
            if marker is not None and marker.device_length == device_length:
                return self._host_hit_result(result, memo.hit_length, device_length)

        # A rematch supersedes the previous lookup even if it misses.
        self._forget_lookup(handle)
        token_mask = torch.zeros(len(token_ids), dtype=torch.bool)
        token_mask[device_length:] = True
        _, hit_length = self.flexkv_connector.lookup_kv(
            token_ids,
            token_mask,
            rid=_request_key(params.req.cache_request_handle),
            sglang_req_id=params.req.rid,
            **namespace_kwargs,
        )
        self._memos()[rid] = _LookupMemo(
            token_count=len(token_ids),
            device_length=device_length,
            hit_length=hit_length,
        )
        if hit_length <= 0:
            return result

        self._load_markers[rid] = _LoadMarker(device_length=device_length)
        return self._host_hit_result(result, hit_length, device_length)

    @staticmethod
    def _host_hit_result(
        result: MatchResult, hit_length: int, device_length: int
    ) -> MatchResult:
        return result._replace(
            last_host_node=result.last_device_node,
            best_match_node=result.last_device_node,
            host_hit_length=hit_length,
            cache_protected_len=device_length,
        )

    def _memos(self) -> dict[str, _LookupMemo]:
        # Created on first use: __getattr__ forwards unknown names to the inner cache.
        return self.__dict__.setdefault("_lookup_memos", {})

    def _forget_lookup(self, handle: CacheRequestHandle) -> None:
        """Release the held lookup and its memo (rematch, load-back, completion, abort)."""
        self._memos().pop(_request_key(handle), None)
        self._release_load_marker(handle)

    def init_load_back(self, params: InitLoadBackParams) -> tuple[int, Any]:
        req = params.req
        if _request_key(req.cache_request_handle) in self._restore_leases:
            raise RuntimeError(
                f"FlexKV load-back before restore commit: rid={_request_key(req.cache_request_handle)}"
            )

        self._memos().pop(_request_key(req.cache_request_handle), None)
        marker = self._load_markers.pop(_request_key(req.cache_request_handle), None)
        if marker is None or params.host_hit_length <= 0:
            self.flexkv_connector.release_pending(
                _request_key(req.cache_request_handle)
            )
            return 0, req.last_node

        device_indices = self._alloc_restore_slots(req, params.host_hit_length)
        if device_indices is None:
            self.flexkv_connector.release_pending(
                _request_key(req.cache_request_handle)
            )
            return 0, req.last_node

        # Register ownership before launching the connector. If launch raises,
        # its write status may be unknown; reset must drain the connector before
        # these slots can be freed safely.
        lease = self._register_restore_lease(req, device_indices)

        if self.flexkv_connector.enable_layerwise:
            loaded, _ = self.flexkv_connector.start_load_kv_layerwise(
                _request_key(req.cache_request_handle), device_indices
            )
        else:
            loaded = self.flexkv_connector.retrieve_kv(
                _request_key(req.cache_request_handle), device_indices
            )

        # Admission planning uses the lookup hit length. Keep load-back
        # all-or-nothing so a successful restore cannot invalidate the checks
        # that deliberately ran before this allocation. Both connector paths
        # normally return either the entire mapping or zero.
        if loaded != device_indices.numel():
            if self.flexkv_connector.enable_layerwise and loaded > 0:
                # The count is not a DMA completion fence. A partial result
                # cannot be freed or used safely. This violates the connector
                # contract and is engine-fatal in the scheduler; the retained
                # lease is diagnostic ownership, not a promise of RPC recovery.
                raise RuntimeError(
                    "Unexpected layerwise restore length: "
                    f"rid={_request_key(req.cache_request_handle)}, retrieved={loaded}, "
                    f"requested={device_indices.numel()}; slots cannot be proven idle"
                )
            self.token_to_kv_pool_allocator.free(lease.device_indices)
            self._commit_restore(req)
            return 0, req.last_node

        if (
            self.supports_swa()
            and self.page_size > 1
            and hasattr(self.token_to_kv_pool_allocator, "alloc_extend_swa_tail")
            and device_indices.numel() > 0
        ):
            restored_end = req.prefix_len + int(device_indices.numel())
            swa_tail_length = min(self.page_size, int(device_indices.numel()))
            # Only the restored tail has SWA slots. Move the window cursors past
            # the rest now, as a linker load does, so a release before any
            # checkpoint frees no SWA it never allocated and the checkpoint
            # inserts that range as a tombstone.
            for name, _ in self._inner_cache.window_sub_pools():
                req.kv.set_evicted_seqlen(
                    name,
                    max(req.kv.get_evicted_seqlen(name), restored_end - swa_tail_length),
                )

        # The restored tail is request-owned until the request's checkpoint
        # inserts it. Keep the pre-restore protection boundary (admission keeps
        # it too: ``load_back_is_cache_owned`` is False) so the inner cache can
        # deduplicate or free every restored slot correctly.
        req.kv.protect_prefix(marker.device_length)
        req._flexkv_uncached_restore = True
        return int(device_indices.numel()), req.last_node

    def load_back_is_cache_owned(self) -> bool:
        # Restored slots stay request-owned until checkpoint inserts them.
        return False

    def prefix_device_indices(self, req: Req) -> torch.Tensor:
        lease = self._validate_restore_lease(req)
        if lease is None:
            return self._inner_cache.prefix_device_indices(req)
        # The restored tail is not in the tree yet; it follows the matched path.
        matched = req.prefix_len - len(lease.device_indices)
        path = self._inner_cache.path_device_indices(req.last_node)
        assert len(path) >= matched, (req.rid, len(path), matched)
        return torch.cat([path[:matched], lease.device_indices])

    def _alloc_restore_slots(
        self, req: Req, host_hit_length: int
    ) -> Optional[torch.Tensor]:
        allocator = self.token_to_kv_pool_allocator
        if self.page_size == 1:
            slots = allocator.alloc(host_hit_length)
        else:
            prefix_length = req.prefix_len
            sequence_length = prefix_length + host_hit_length
            prefix_lengths = torch.tensor(
                [prefix_length], dtype=torch.int64, device=self.device
            )
            prefix_lengths_cpu = torch.tensor([prefix_length], dtype=torch.int64)
            sequence_lengths = torch.tensor(
                [sequence_length], dtype=torch.int64, device=self.device
            )
            sequence_lengths_cpu = torch.tensor([sequence_length], dtype=torch.int64)
            last_location = self._last_prefix_location(req)
            if hasattr(allocator, "alloc_extend_swa_tail") and self.supports_swa():
                # FlexKV stores one page of SWA/state sidecars for a full-prefix hit.
                swa_tail_length = min(self.page_size, host_hit_length)
                slots = allocator.alloc_extend_swa_tail(
                    prefix_lengths,
                    prefix_lengths_cpu,
                    sequence_lengths,
                    sequence_lengths_cpu,
                    last_location,
                    host_hit_length,
                    swa_tail_length,
                )
            else:
                slots = allocator.alloc_extend(
                    prefix_lengths,
                    prefix_lengths_cpu,
                    sequence_lengths,
                    sequence_lengths_cpu,
                    last_location,
                    host_hit_length,
                )

        if slots is not None:
            return slots

        # A paged tail restore takes the whole FULL span but only the SWA tail.
        swa_need = (
            min(self.page_size, host_hit_length)
            if self.page_size > 1 and hasattr(allocator, "alloc_extend_swa_tail")
            else host_hit_length
        )
        window_pools = allocator.window_pool_names()
        self._inner_cache.evict_for_alloc(
            KVDemand(
                full_tokens=host_hit_length,
                window_tokens={name: swa_need for name in window_pools},
            ).completed(window_pools)
        )
        if self.page_size == 1:
            return allocator.alloc(host_hit_length)
        return self._alloc_restore_slots_once(req, host_hit_length)

    def _alloc_restore_slots_once(
        self, req: Req, host_hit_length: int
    ) -> Optional[torch.Tensor]:
        """Retry the paged allocation once after eviction."""
        allocator = self.token_to_kv_pool_allocator
        prefix_length = req.prefix_len
        sequence_length = prefix_length + host_hit_length
        prefix_lengths = torch.tensor(
            [prefix_length], dtype=torch.int64, device=self.device
        )
        prefix_lengths_cpu = torch.tensor([prefix_length], dtype=torch.int64)
        sequence_lengths = torch.tensor(
            [sequence_length], dtype=torch.int64, device=self.device
        )
        sequence_lengths_cpu = torch.tensor([sequence_length], dtype=torch.int64)
        last_location = self._last_prefix_location(req)
        if hasattr(allocator, "alloc_extend_swa_tail") and self.supports_swa():
            return allocator.alloc_extend_swa_tail(
                prefix_lengths,
                prefix_lengths_cpu,
                sequence_lengths,
                sequence_lengths_cpu,
                last_location,
                host_hit_length,
                min(self.page_size, host_hit_length),
            )
        return allocator.alloc_extend(
            prefix_lengths,
            prefix_lengths_cpu,
            sequence_lengths,
            sequence_lengths_cpu,
            last_location,
            host_hit_length,
        )

    def _last_prefix_location(self, req: Req) -> torch.Tensor:
        if req.prefix_len > 0:
            prefix = self._inner_cache.path_device_indices(req.last_node)
            return prefix[req.prefix_len - 1 : req.prefix_len].to(
                device=self.device, dtype=torch.int64
            )
        return torch.tensor([-1], dtype=torch.int64, device=self.device)

    def checkpoint(self, req: Req, *, up_to: int, **kwargs) -> None:
        self._validate_restore_lease(req)
        finished = req.finished()
        # A checkpoint short of the prompt end stashes a chunked prefill.
        chunked = not finished and up_to < len(req.origin_input_ids)
        grid_tokens = self._swa_grid_tokens
        # Prefix length as of the previous chunk boundary; the inner insert
        # below advances it to this chunk's end.
        prev_protected_len = (
            req.kv.cache_protected_len if chunked and grid_tokens > 0 else 0
        )
        token_ids = req.full_untruncated_fill_ids[:up_to]
        self._inner_cache.checkpoint(req, up_to=up_to, **kwargs)
        self._commit_restore(req)

        if chunked:
            if grid_tokens > 0:
                self._store_grid_point(req, token_ids, prev_protected_len, grid_tokens)
            return
        if finished:
            self._forget_lookup(req.cache_request_handle)
        self._store_prefix(req, token_ids)

    def on_release(self, req: Req, *, checkpointed: bool) -> None:
        # free_kv_row has already returned every restored slot the checkpoint
        # did not insert, so the lease only has to be forgotten here.
        self._inner_cache.on_release(req, checkpointed=checkpointed)
        self._commit_restore(req)
        self._forget_lookup(req.cache_request_handle)

    def _store_grid_point(
        self,
        req: Req,
        token_ids: Sequence[int],
        prev_protected_len: int,
        grid_tokens: int,
    ) -> None:
        """Store at a chunk boundary when the prefix crosses a grid multiple.

        The store must follow the inner insert: only then is this chunk's SWA
        page under ``cache_protected_len``, which ``Req.kv.window_dead_lo``
        makes a floor for window eviction, so the page the D2H reads cannot be
        freed beneath it.
        """
        aligned_length = len(token_ids) // self.page_size * self.page_size
        if aligned_length // grid_tokens == prev_protected_len // grid_tokens:
            return
        self._store_prefix(req, token_ids)

    def _store_prefix(self, req: Req, token_ids: Sequence[int]) -> None:
        """Store a page-aligned prefix and its exact SWA/state snapshot."""
        namespace_kwargs = _namespace_kwargs(
            self.flexkv_connector, req.extra_key, req.cache_salt
        )
        if namespace_kwargs is None:
            return
        aligned_length = len(token_ids) // self.page_size * self.page_size
        if aligned_length <= 0:
            return
        token_ids = list(token_ids[:aligned_length])
        key = RadixKey(
            array("q", token_ids),
            req.extra_key,
            is_bigram=self._inner_cache.tree_core.is_eagle,
            cache_salt=req.cache_salt,
        )
        match = self._inner_cache.match_prefix(MatchPrefixParams(key=key))
        node = match.last_device_node
        if self._inner_cache.is_root(node) or match.device_prefix_len == 0:
            return
        indices = self._inner_cache.path_device_indices(node)[
            : match.device_prefix_len
        ]
        if indices.numel() < len(token_ids):
            token_ids = token_ids[: indices.numel()]
        if not token_ids or len(token_ids) != indices.numel():
            return

        lock_result = self._inner_cache.inc_lock_ref(node)
        with self._node_lock:
            store_key = f"{_request_key(req.cache_request_handle)}:flexkv-store:{self._store_generation}"
            self._store_generation += 1
        pending = _StoreRequest(
            store_key=store_key,
            sglang_req_id=req.rid,
            token_ids=token_ids,
            kv_indices=indices,
            namespace=namespace_kwargs.get("namespace"),
        )
        try:
            task_id = self._launch_store(pending)
        except Exception:
            self._inner_cache.dec_lock_ref(node, lock_result.to_dec_params())
            raise
        if task_id < 0:
            self._inner_cache.dec_lock_ref(node, lock_result.to_dec_params())
            return
        with self._node_lock:
            self._inflight_store_nodes[store_key] = (
                node,
                lock_result.to_dec_params(),
            )

    def _launch_store(self, pending: _StoreRequest) -> int:
        indices = pending.kv_indices
        store_stream = getattr(self.flexkv_connector, "store_stream", None)
        if store_stream is None:
            store_stream = torch.cuda.current_stream()
        with self._store_profile_scope("flexkv.store.wait_producer_stream"):
            store_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(store_stream):
            if self.page_size > 1:
                with self._store_profile_scope("flexkv.store.slot_mapping_to_cpu"):
                    page_reps = indices[:: self.page_size]
                    page_reps = page_reps.to(device="cpu", dtype=torch.int64)
                with self._store_profile_scope("flexkv.store.slot_mapping_validate"):
                    page_ids = page_reps // self.page_size
                    unique_pages = torch.unique(page_ids)
                    aligned = bool((page_reps % self.page_size == 0).all())
                if not aligned or unique_pages.numel() != page_ids.numel():
                    raise RuntimeError(
                        "FlexKV D2H received an invalid GPU slot mapping: "
                        f"rid={pending.store_key}, pages={page_ids.numel()}, "
                        f"unique_pages={unique_pages.numel()}, aligned={aligned}"
                    )
            with self._store_profile_scope("flexkv.store.connector_store_kv"):
                return self.flexkv_connector.store_kv(
                    pending.store_key,
                    pending.token_ids,
                    indices,
                    sglang_req_id=pending.sglang_req_id,
                    **(
                        {"namespace": pending.namespace}
                        if pending.namespace is not None
                        else {}
                    ),
                )

    def _store_profile_scope(self, name: str):
        if not self.__dict__.get("_profile_store_stages", False):
            return nullcontext()
        return torch.profiler.record_function(name)

    # Local memory pressure can make eviction asymmetric across TP/CP ranks, so
    # evict (forwarded to the inner cache) never polls FlexKV: completion uses
    # a cross-rank scatter and belongs to the synchronized hook below. The
    # inner cache cannot evict active store nodes because their lock refs remain.

    def check_hicache_events(self) -> None:
        self._drain_completed_stores()
        self.flexkv_connector.drain_launched_loads()

    def transfers_in_flight(self) -> bool:
        # A store pins its source node until the connector reports completion.
        return bool(self._inflight_store_nodes) or self._inner_cache.transfers_in_flight()

    def _drain_completed_stores(self) -> None:
        completed = self.flexkv_connector.check_completed_stores()
        if not completed:
            return
        with self._node_lock:
            for rid in completed:
                tracked = self._inflight_store_nodes.pop(rid, None)
                if tracked is not None:
                    node, dec_params = tracked
                    self._inner_cache.dec_lock_ref(node, dec_params)

    def _abandon_attempt(self, handle: CacheRequestHandle) -> None:
        self._inner_cache._abandon_attempt(handle)
        rid = _request_key(handle)
        self._load_markers.pop(rid, None)
        self._memos().pop(rid, None)
        self.flexkv_connector.release_pending(rid)
        self.flexkv_connector.cancel_prefetch(rid)
        # Queue-limit/timeout aborts can finish without a checkpoint/release.
        # Remove the scheduling guard, but keep a separate allocation ledger:
        # dropping the only slot record would leak such pre-admission restores.
        lease = self._restore_leases.pop(rid, None)
        if lease is not None:
            self._aborted_restore_leases[lease.generation] = lease
        # Preserve request cleanup flags/boundaries. Scheduled requests still
        # release through release_kv_cache; orphaned allocations await an idle
        # flush, whose connector reset fences H2D before freeing them.

    # Abstract on BasePrefixCache, so defined here rather than forwarded below.
    def evict(self, params: EvictParams) -> EvictResult:
        return self._inner_cache.evict(params)

    def inc_lock_ref(self, node: Any) -> IncLockRefResult:
        return self._inner_cache.inc_lock_ref(node)

    def dec_lock_ref(self, node: Any, params: Optional[DecLockRefParams] = None) -> Any:
        return self._inner_cache.dec_lock_ref(node, params)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        inner = self.__dict__.get("_inner_cache")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)


def _forward_to_inner_cache(name: str):
    def forward(self, *args, **kwargs):
        return getattr(self._inner_cache, name)(*args, **kwargs)

    forward.__name__ = name
    return forward


# BasePrefixCache defines defaults for these, so __getattr__ never forwards
# them; otherwise the scheduler would see the defaults (no window sub-pools,
# zero evictable/protected tokens, no locks) instead of the inner cache. Every
# one this adapter or its mixin does not override goes to the inner cache.
# ``finish`` stays: it routes an abort through this adapter's _abandon_attempt.
for _name, _attr in list(vars(BasePrefixCache).items()):
    if (
        callable(_attr)
        and not _name.startswith("__")
        and _name != "finish"
        and getattr(FlexKVHybridRadixCache, _name) is _attr
    ):
        setattr(FlexKVHybridRadixCache, _name, _forward_to_inner_cache(_name))
del _name, _attr
