"""Per-step planning of mix-dcp, the mixed DP/CP prefill: DP-attention ranks whose long requests are split into
segments that several ranks compute (segment context parallelism, layers/attention/dsv4/mix_dcp_exchange.py).

A step computes at most world x chunk tokens, shared out before admission (CPU all-gather) by SGLANG_MIX_DCP_ADMIT:

* fcfs (default): the ranks gather their demand, the tokens each would compute in arrival order, its chunked request
  first, at most world x chunk, and unsplittable requests at most ``hard``. If they want more than the step holds, it
  is shared max-min fairly: a rank that wants less than an equal share gets all of it, the others the same amount.
  Each rank then admits its own requests first come first served up to its share, the last one possibly chunked.
* edf (earliest deadline first): a request is due ``SLACK`` x its new tokens / the measured tokens per second after
  it is first seen. The ranks gather their earliest-due requests and give the step's tokens out in due order over all
  ranks, one chunked request per rank and unsplittable requests at most ``hard`` per rank; a rank's chunked request
  gets at least a page.

After admission the ranks all-gather what they admitted and run the same planner, which balances the token counts:
ranks above a level hand the leading tokens of their requests to ranks below it. The level starts at the larger of the
mean load and the largest load a rank cannot hand off, and rises a page at a time until the moves fit. Requests with
fewer than two pages in the step stay whole, segments are whole pages, and a helper takes rows only while its KV pool
holds the request's prefix and the rows. Moves take first the requests with the least prefix per movable row, and give
them to the helper with the most room, so a request goes to as few helpers as possible.

A split request keeps its rank (the owner): the owner computes the last segment and ends the step holding the whole KV
and the window, so its radix cache and FlexKV stores are unchanged. Its batch row is the whole admitted extend, cut to
the last segment after allocation (``_cut_rows``); the rows before it are written by the exchanges. The other ranks
(helpers) run their segment as a transient request that holds its own prefix pages and the window page before the
segment, freed after the step. Token ids of the helper segments go from the owner after planning (CPU all-to-all),
and the prefix pages go inside the layers, or with SGLANG_MIX_DCP_SIDE=1 on a side stream right away, while the batch
is built (mix_dcp_exchange.send_prefix).

Enabled with SGLANG_MIX_DCP=1 for DeepSeek-V4 (compress ratios 4 and 128) under DP attention (attention TP 1) with
the overlap scheduler and the prefill CUDA graph off, on a non-PD or PD prefill worker. SGLANG_MIX_DCP_HARD_TOKENS
bounds the tokens a rank computes in a step (default 2 x chunk)."""
from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import time
from array import array
from contextlib import contextmanager
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.srt.layers.attention.dsv4 import mix_dcp_exchange
from sglang.srt.layers.attention.dsv4.mix_dcp_exchange import SegGroup, SegPlan
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
    move,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

SIDE = os.environ.get("SGLANG_MIX_DCP_SIDE", "0") == "1"  # 1: prefix pages on a side stream (deadlocks next to the Cake MoE)
ADMIT = os.environ.get("SGLANG_MIX_DCP_ADMIT", "fcfs")
assert ADMIT in ("fcfs", "edf"), f"SGLANG_MIX_DCP_ADMIT must be fcfs or edf, not {ADMIT}"
SLACK = 2.0
LOG_EVERY = 500
N_ITEMS = 16
N_CAND = 32
HDR = 8
HIST = 8  # real token ids a helper gets before its segment
F_SPLIT, F_CHUNKED = 1, 2


def requested() -> bool:
    return os.environ.get("SGLANG_MIX_DCP") == "1"


def enabled(scheduler: "Scheduler") -> bool:
    if not requested():
        return False
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        check_cuda_graph_backend,
    )
    from sglang.srt.runtime_context import get_parallel

    par = get_parallel()
    pool = scheduler.tp_worker.model_runner.token_to_kv_pool
    ratios = set(getattr(pool, "compression_ratios", []) or [])
    problems = []
    if par.attn_dp_size != par.tp_size or par.attn_dp_size < 2:
        problems.append("needs DP attention with attention TP 1")
    if scheduler.enable_overlap:
        problems.append("needs --disable-overlap-schedule")
    if scheduler.page_size != 256:
        problems.append("needs 256-token pages")
    if par.pp_size != 1:
        problems.append("no pipeline parallelism")
    if not scheduler.spec_algorithm.is_none():
        problems.append("no speculative decoding")
    if scheduler.disaggregation_mode == DisaggregationMode.DECODE:
        problems.append("runs on prefill or non-PD workers only")
    if scheduler.is_mixed_chunk:
        problems.append("no mixed chunked prefill")
    if not ratios or not ratios <= {0, 4, 128} or getattr(pool, "swa_kv_pool", None) is None:
        problems.append("needs DeepSeek-V4 (compress ratios 4/128) with paged SWA")
    if getattr(pool, "uniform_fp8", False) or getattr(pool, "_unified_kv", False):
        problems.append("needs the paged KV layout (no trtllm uniform fp8, no unified KV)")
    if not check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED):
        problems.append("needs the prefill CUDA graph off")
    if problems:
        logger.warning("SGLANG_MIX_DCP=1 ignored: " + "; ".join(problems))
        return False
    return True


def _rid_hash(rid) -> int:
    return int.from_bytes(hashlib.blake2b(str(rid).encode(), digest_size=8).digest(), "little") >> 1


def fair_share(demand: List[int], pool: int, page: int) -> List[int]:
    """Max-min fair split of a step's ``pool`` tokens: if the ranks want more, those that want less than an equal share
    get all of it and the others an equal share of the rest (whole pages)."""
    if sum(demand) <= pool:
        return list(demand)
    left, level = pool, 0.0
    order = sorted(demand)
    for i, d in enumerate(order):
        share = left / (len(order) - i)
        if d > share:
            level = share
            break
        left -= d
    return [d if d <= level else max(page, int(level) // page * page) for d in demand]


def edf_quota(cands, world: int, pool: int, hard: int, page: int) -> Dict[int, int]:
    """Tokens per request of this step from cands = [(due, rank, rid, need, flags)]: the pool in due order, at most
    one chunked request per rank (the one it has, else the first that does not fit whole), requests without F_SPLIT
    at most ``hard`` per rank; a rank's chunked request gets at least a page. Quotas are whole pages, as admission
    charges them (a quota short of a page would make admission chunk a request that should fit)."""
    left, fixed, quota = pool, [0] * world, {}
    partial = [False] * world
    for _, r, _, _, f in cands:
        partial[r] = partial[r] or bool(f & F_CHUNKED)
    for _, r, h, need, f in sorted(cands):
        if left <= 0:
            break
        need = -(-need // page) * page
        k = min(need, left if f & F_SPLIT else min(left, hard - fixed[r]))
        if k < need:
            if partial[r] and not f & F_CHUNKED:
                continue
            k = k // page * page
            if k < page:
                continue
            partial[r] = True
        elif f & F_CHUNKED:
            partial[r] = False
        if not f & F_SPLIT:
            fixed[r] += k
        quota[h] = k
        left -= k
    for _, r, h, need, f in cands:
        if f & F_CHUNKED and h not in quota:
            quota[h] = page
    return quota


@dataclasses.dataclass
class Item:
    owner: int
    rid: int
    p: int
    e: int
    n: int
    flags: int
    helpers: Dict[int, int] = dataclasses.field(default_factory=dict)  # rank -> rows, in position order

    @property
    def w(self) -> int:
        return self.e - self.p - sum(self.helpers.values())


@dataclasses.dataclass
class Report:
    tokens: int
    budget: int
    cap: int
    slots: int
    hard: int
    items: List[Item]
    wcap: int = 1 << 62


class Planner:
    """Deterministic: every rank runs it on the same gathered reports."""

    def __init__(self, reports: List[Report], page: int):
        self.r = reports
        self.page = page
        self.world = len(reports)
        self.tok = [rep.tokens for rep in reports]
        self.cap = [rep.cap for rep in reports]
        self.wcap = [rep.wcap for rep in reports]
        self.slots = [rep.slots for rep in reports]

    def floor(self, x) -> int:
        return int(x) // self.page * self.page

    def plan(self) -> Tuple[List[Item], List[Item]]:
        """Returns (split requests, requests only cut back on their owner)."""
        items = [it for rep in self.r for it in rep.items if it.flags & F_SPLIT]
        if not items:
            return [], []
        e0 = {id(it): it.e for it in items}
        fixed = list(self.tok)
        for it in items:
            fixed[it.owner] -= max(0, it.w - self.page)
        level = max(-(-sum(self.tok) // self.world), max(fixed))
        while level < max(self.tok):
            moves = self._fill(items, level)
            if moves is not None:
                for it, h, rows in moves:
                    self._give(it, h, rows)
                break
            level += self.page
        self._trim(items)
        out, cut = [], []
        for it in items:
            if it.e < it.n and it.e % self.page and self.floor(it.e) - it.p - sum(it.helpers.values()) >= 1:
                self.tok[it.owner] -= it.e - self.floor(it.e)
                it.e = self.floor(it.e)
            if it.helpers:
                out.append(it)
            elif it.e != e0[id(it)]:
                cut.append(it)
        return out, cut

    def _fill(self, items: List[Item], level: int) -> Optional[List[Tuple[Item, int, int]]]:
        """Moves (request, helper, rows) that bring every rank to ``level`` or below, or None if they do not fit."""
        tok, cap, wcap, slots = list(self.tok), list(self.cap), list(self.wcap), list(self.slots)
        moved: Dict[int, int] = {}
        joined = set()
        moves = []
        for o in sorted(range(self.world), key=lambda r: (-tok[r], r)):
            need = -(-(tok[o] - level) // self.page) * self.page
            if need <= 0:
                continue
            mine = sorted((it for it in items if it.owner == o),
                          key=lambda it: (it.p / max(1, it.w - self.page), it.rid))
            for it in mine:
                while need > 0:
                    left = self.floor(it.w - self.page - moved.get(id(it), 0))
                    if left < self.page:
                        break
                    best = None
                    for h in range(self.world):
                        if h == o:
                            continue
                        new = (id(it), h) not in joined
                        prefix = it.e if new else 0
                        if new and slots[h] < 1:
                            continue
                        room = self.floor(min(level, self.r[h].hard) - tok[h])
                        rows = self.floor(min(need, left, room, cap[h] - prefix, wcap[h] - (self.page if new else 0)))
                        if rows < self.page:
                            continue
                        key = (room, -h)
                        if best is None or key > best[0]:
                            best = (key, h, rows, prefix, new)
                    if best is None:
                        break
                    _, h, rows, prefix, new = best
                    if new:
                        slots[h] -= 1
                    joined.add((id(it), h))
                    cap[h] -= rows + prefix
                    wcap[h] -= rows + (self.page if new else 0)
                    tok[h] += rows
                    tok[o] -= rows
                    moved[id(it)] = moved.get(id(it), 0) + rows
                    need -= rows
                    moves.append((it, h, rows))
            if need > 0:
                return None
        return moves

    def _give(self, it: Item, h: int, rows: int) -> None:
        if h not in it.helpers:
            self.slots[h] -= 1
            self.cap[h] -= it.e
            self.wcap[h] -= self.page
        self.cap[h] -= rows
        self.wcap[h] -= rows
        it.helpers[h] = it.helpers.get(h, 0) + rows
        self.tok[h] += rows
        self.tok[it.owner] -= rows

    def _trim(self, items: List[Item]) -> None:
        """A rank still over ``hard`` (its helpers had no room) gives back the end of its chunked request."""
        for it in items:
            o = it.owner
            over = self.tok[o] - self.r[o].hard
            if over <= 0 or not it.flags & F_CHUNKED or it.e >= it.n:
                continue
            s = it.p + sum(it.helpers.values())
            e = max(self.floor(it.e - over), self.floor(s) + self.page)
            if e < it.e:
                self.tok[o] -= it.e - e
                it.e = e


class MixDcpScheduler:
    def __init__(self, scheduler: "Scheduler"):
        from sglang.srt.runtime_context import get_parallel

        self.s = scheduler
        par = get_parallel()
        self.rank = par.tp_rank
        self.world = par.tp_size
        self.cpu_group = par.tp_group.cpu_group
        self.page = scheduler.page_size
        self.chunk = scheduler.chunked_prefill_size
        self.hard = int(os.environ.get("SGLANG_MIX_DCP_HARD_TOKENS", 2 * self.chunk))
        self.step_budget = self.chunk
        # helpers may evict at most this many cached tokens of a rank per step (as SGLANG_ADAPTIVE_CP_EVICT_FRAC)
        self.evict_budget = int(float(os.environ.get("SGLANG_MIX_DCP_EVICT_FRAC", 0.05))
                                * scheduler.max_total_num_tokens)
        assert self.page == 256, "segment boundaries assume 256-token pages"
        self.helper_list = KeyedReqList(ListKind.MIX_DCP)
        self.groups: List[Tuple[Item, SegGroup]] = []
        self.helpers: List["Req"] = []
        self.owned: Dict[int, "Req"] = {}
        self.reported: Dict[int, "Req"] = {}
        self.quota: Dict[int, int] = {}
        self.partial: set = set()
        self.blocked = False
        self.rate = float(self.world * self.chunk)  # tokens per second, a moving average over the steps
        self.t_step, self.step_tokens = time.monotonic(), 0
        self.budget_steps = 0
        self.synced = False
        self.steps = 0
        self.side = False
        if SIDE:
            mix_dcp_exchange.init_side_group(par.tp_group.ranks)
            self.side = mix_dcp_exchange.side_available()
        mix_dcp_exchange.warm_up(self.world)
        logger.info(f"mix_dcp on: rank {self.rank}/{self.world}, chunk {self.chunk}, hard {self.hard}, "
                    f"admit {ADMIT}, side {self.side}")

    def request_lists(self):
        return {ListKind.MIX_DCP: self.helper_list}

    def floor(self, x) -> int:
        return int(x) // self.page * self.page

    # ---- this rank's own admission ----------------------------------------------------------------------------------

    def begin_step(self) -> None:
        self.synced = False
        self.groups, self.helpers, self.owned = [], [], {}
        mix_dcp_exchange.set_current(None)
        now = time.monotonic()
        if self.step_tokens:
            self.rate = 0.9 * self.rate + 0.1 * self.step_tokens / max(1e-3, now - self.t_step)
        self.t_step, self.step_tokens = now, 0
        self.blocked = False
        if ADMIT == "edf":
            self._edf(now)
        else:
            self._budget()

    def admit_budget(self, chunk: int) -> int:
        if ADMIT == "edf":
            # a request cut to its quota ends the admission loop, so it goes after the whole ones
            def order(r):
                h = _rid_hash(r.rid)
                return 2 if h not in self.quota else int(h in self.partial), getattr(r, "mix_dcp_dl", float("inf"))

            self.s.waiting_queue.reorder(sorted(self.s.waiting_queue, key=order))
        return max(self.page, self.step_budget)

    @contextmanager
    def share(self, adder, req: Optional["Req"]):
        """edf: a request takes at most its quota of the step."""
        orig = adder.rem_chunk_tokens
        q = self.quota.get(_rid_hash(req.rid)) if ADMIT == "edf" and req is not None else None
        want = self._want(req) if q else 0
        lim = max(self.page, self.floor(q)) if q and want > q else None
        if lim is None or orig is None or lim >= orig:
            yield
            return
        adder.rem_chunk_tokens = lim
        try:
            yield
        finally:
            adder.rem_chunk_tokens = orig - (lim - adder.rem_chunk_tokens)

    def defer(self, adder, req: "Req") -> bool:
        """A request that would be a rank's second chunked request waits (under fcfs with everything behind it);
        under edf also a request without a quota."""
        want = self._want(req)
        chunked = self.s.chunked_req is not None or adder.new_chunked_req is not None
        if ADMIT == "edf":
            q = self.quota.get(_rid_hash(req.rid))
            return q is None or (want > q and chunked)
        if not self.blocked and chunked and adder.rem_chunk_tokens is not None:
            self.blocked = -(-want // self.page) * self.page > adder.rem_chunk_tokens
        return self.blocked

    @staticmethod
    def _want(req: "Req") -> int:
        return len(req.full_untruncated_fill_ids) - req.prefix_len - req.host_hit_length

    def _edf(self, now: float) -> None:
        """Every rank calls it once per iteration, before admission: due times on first sight, then the quotas of the
        step from every rank's earliest-due requests."""
        s, mine = self.s, []
        c = s.chunked_req
        if c is not None and c.extend_end < len(c.full_untruncated_fill_ids):
            split = F_SPLIT if self._splittable(c, c.extend_end) else 0
            mine.append((getattr(c, "mix_dcp_dl", now), len(c.full_untruncated_fill_ids) - c.extend_end,
                         F_CHUNKED | split, c))
        for req in list(s.waiting_queue):
            if req is c or s.tree_cache.has_uncommitted_restore(req):
                continue
            new = self._new_tokens(req)
            if getattr(req, "mix_dcp_dl", None) is None:
                req.mix_dcp_dl = now + SLACK * new / self.rate
            split = new >= 2 * self.page and self._splittable(req, req.prefix_len + req.host_hit_length)
            mine.append((req.mix_dcp_dl, new, F_SPLIT if split else 0, req))
        mine = sorted(mine, key=lambda x: (-(x[2] & F_CHUNKED), x[0]))[:N_CAND]
        flat = [v for dl, need, f, req in mine for v in (int(dl * 1e6), _rid_hash(req.rid), need, f)]
        t = torch.tensor([len(mine)] + flat + [0] * (4 * (N_CAND - len(mine))), dtype=torch.int64)
        out = [torch.empty_like(t) for _ in range(self.world)]
        dist.all_gather(out, t, group=self.cpu_group)
        cands = []
        for r, o in enumerate(out):
            v = o.tolist()
            cands += [(v[1 + 4 * i], r, v[2 + 4 * i], v[3 + 4 * i], v[4 + 4 * i]) for i in range(v[0])]
        quota = edf_quota(cands, self.world, self.world * self.chunk, self.hard, self.page)
        self.quota = {h: quota[h] for _, r, h, _, _ in cands if r == self.rank and h in quota}
        self.partial = {h for _, r, h, need, _ in cands if r == self.rank and quota.get(h, need) < need}
        self.step_budget = sum(self.quota.values())
        if cands:
            self.budget_steps += 1
            if self.rank == 0 and (self.budget_steps <= 5 or self.budget_steps % LOG_EVERY == 0):
                tok = [sum(quota.get(h, 0) for _, r2, h, _, _ in cands if r2 == r) for r in range(self.world)]
                logger.info(f"mix_dcp edf {self.budget_steps}: {len(cands)} candidates, {len(quota)} admitted, "
                            f"tokens {tok}, rate {self.rate:.0f}/s")

    def _new_tokens(self, req: "Req") -> int:
        """Tokens a waiting request needs, from its cached prefix at first sight (the match admission repeats)."""
        new = getattr(req, "mix_dcp_new", None)
        if new is not None:
            return new
        s = self.s
        if s.enable_hicache_storage or s.enable_flexkv or s.enable_lmcache or s.enable_unified_cache_external_linker:
            if not s.tree_cache.check_prefetch_progress(req.cache_request_handle):
                return max(1, req.seqlen - req.prefix_len)
            loaded, start = s.tree_cache.pop_prefetch_loaded_span(req.cache_request_handle)
            if loaded > 0:
                req.storage_hit_length = loaded
                req.storage_hit_start = start
                req.host_hit_is_storage = False
        from sglang.srt.mem_cache.capacity import shares_memory

        defer_cow_slot = shares_memory(s.token_to_kv_pool_allocator)
        req.init_next_round_input(s.tree_cache, defer_cow_slot=defer_cow_slot)
        if defer_cow_slot:
            s._drop_unadmitted_match(req)
        new = req.mix_dcp_new = max(1, self._want(req))
        return new

    def _budget(self) -> None:
        """Every rank calls it once per iteration, before admission: this rank's share of the step's world x chunk
        tokens, from every rank's first-come-first-served demand."""
        s, pool = self.s, self.world * self.chunk
        demand = fixed = 0
        c = s.chunked_req
        if c is not None and c.extend_end < len(c.full_untruncated_fill_ids):
            demand = len(c.full_untruncated_fill_ids) - c.extend_end
            if not self._splittable(c, c.extend_end):
                demand = fixed = min(demand, self.hard)
        for req in list(s.waiting_queue):
            if demand >= pool:
                break
            if req is c or s.tree_cache.has_uncommitted_restore(req):
                continue
            new = -(-self._new_tokens(req) // self.page) * self.page
            if new < 2 * self.page or not self._splittable(req, req.prefix_len + req.host_hit_length):
                if fixed + new > self.hard:
                    break
                fixed += new
            demand += new
        t = torch.tensor([min(demand, pool)], dtype=torch.int64)
        out = [torch.empty_like(t) for _ in range(self.world)]
        dist.all_gather(out, t, group=self.cpu_group)
        want = [int(x.item()) for x in out]
        share = fair_share(want, pool, self.page)
        self.step_budget = share[self.rank]
        if any(want):
            self.budget_steps += 1
            if self.rank == 0 and (self.budget_steps <= 5 or self.budget_steps % LOG_EVERY == 0):
                logger.info(f"mix_dcp budget {self.budget_steps}: want {want} get {share}")

    def _splittable(self, req: "Req", start: Optional[int] = None) -> bool:
        n = len(req.full_untruncated_fill_ids)
        start = req.prefix_len if start is None else start
        return (start % self.page == 0
                and not (req.return_logprob and 0 <= req.logprob_start_len < n)
                and not self.s.tree_cache.has_uncommitted_restore(req)
                and (req.kv.holds_kv or (req.host_hit_length == 0 and req.storage_hit_length == 0))
                and req.multimodal_inputs is None
                and req.input_embeds is None
                and req.positional_embed_overrides is None
                and req.token_indices_to_pool is None
                and req.lora_id is None
                and req.grammar is None
                and req.beam_group is None
                and not req.return_hidden_states
                and req.session is None)

    # ---- gather and plan ------------------------------------------------------------------------------------------

    def _capacity(self, own_tokens: int, new_reqs: int) -> Tuple[int, int, int]:
        """Full-pool tokens and window-pool tokens a helper may take, and free request rows: a helper takes full pages
        for its prefix and rows, window pages only for its rows and the page before them."""
        s = self.s
        alloc = s.token_to_kv_pool_allocator
        budget = alloc.create_prefill_budget(s.tree_cache)
        cap = min(int(budget.remaining_total), alloc.owner_available_size() + self.evict_budget)
        cap -= own_tokens + 8 * self.page
        wcap = cap
        if s.token_to_kv_pool_allocator.window_pool_names():
            wcap = int(budget.remaining_window_tokens) - own_tokens - 8 * self.page
        slots = s.req_to_token_pool.available_size() - new_reqs
        return max(0, cap), max(0, wcap), max(0, slots)

    def _report(self, reqs: List["Req"], chunked: List["Req"], can_help: bool) -> torch.Tensor:
        t = torch.zeros(HDR + 6 * N_ITEMS, dtype=torch.int64)
        tokens = sum(r.extend_end - r.prefix_len for r in reqs)
        cap, wcap, slots = self._capacity(tokens, sum(1 for r in reqs if not r.kv.holds_kv))
        if not can_help:
            cap = wcap = slots = 0
        items = []
        for r in reqs:
            p, e, n = r.prefix_len, r.extend_end, len(r.full_untruncated_fill_ids)
            if e - p < 2 * self.page or not self._splittable(r):
                continue
            chunk = e < n and any(r is c for c in chunked)
            items.append((e - p, r, p, e, n, F_SPLIT | (F_CHUNKED if chunk else 0)))
        items.sort(key=lambda x: -x[0])
        items = items[:N_ITEMS]
        self.reported = {}
        t[:HDR] = torch.tensor([1, tokens, self.step_budget, cap, slots, len(items), wcap, self.hard])
        for i, (_, r, p, e, n, flags) in enumerate(items):
            h = _rid_hash(r.rid)
            self.reported[h] = r
            t[HDR + 6 * i:HDR + 6 * i + 6] = torch.tensor([h, p, e, n, flags, 0])
        return t

    @staticmethod
    def _parse(rank: int, t: torch.Tensor) -> Report:
        v = t.tolist()
        items = [Item(rank, *v[HDR + 6 * i:HDR + 6 * i + 5]) for i in range(v[5])]
        return Report(tokens=v[1], budget=v[2], cap=v[3], slots=v[4], hard=v[7], items=items, wcap=v[6])

    def apply(self, adder, reqs: List["Req"], chunked: List["Req"], can_help: bool = True) -> None:
        """Gather, plan and apply; every rank calls it exactly once per iteration, before its prefill batch is
        allocated (``reqs`` = its admitted requests, ``chunked`` = those still chunked after this step)."""
        assert not self.synced
        self.synced = True
        tokens = sum(r.extend_end - r.prefix_len for r in reqs)
        for req in chunked:
            p, e, n = req.prefix_len, req.extend_end, len(req.full_untruncated_fill_ids)
            if tokens > self.hard and not self._splittable(req) and self.floor(e - (tokens - self.hard)) > p:
                cut = self.floor(e - (tokens - self.hard))
                tokens -= e - cut
                e = cut
            if e < n and e % self.page and self.floor(e) > p:
                e = self.floor(e)
            req.extend_end = e
        mine = self._report(reqs, chunked, can_help)
        out = [torch.empty_like(mine) for _ in range(self.world)]
        dist.all_gather(out, mine, group=self.cpu_group)
        reports = [self._parse(r, out[r]) for r in range(self.world)]
        self.step_tokens = sum(rep.tokens for rep in reports)
        plan, cut = Planner(reports, self.page).plan()
        for it in cut:
            if it.owner == self.rank:
                self.reported[it.rid].extend_end = it.e
        if not plan:
            return
        self.steps += 1
        if self.rank == 0 and (self.steps <= 20 or self.steps % 100 == 0):
            logger.info(f"mix_dcp step {self.steps}: " + "; ".join(
                f"{it.rid % 10**6} r{it.owner} [{it.p},{it.e}) helpers {it.helpers}" for it in plan))
        for it in plan:
            ranks = list(it.helpers) + [it.owner]
            bounds = [it.p]
            for h in it.helpers:
                bounds.append(bounds[-1] + it.helpers[h])
            bounds.append(it.e)
            self.groups.append((it, SegGroup(bounds=bounds, ranks=ranks)))
        ids = self._exchange_ids()
        rows = {}
        for it, g in self.groups:
            if it.owner == self.rank:
                req = self.reported[it.rid]
                assert req.prefix_len == g.bounds[0], (req.prefix_len, g)
                req.extend_end = g.bounds[-1]
                self.owned[it.rid] = req
                g.local, rows[id(g)] = len(g.ranks) - 1, self._prefix_slots(req)
            elif self.rank in it.helpers:
                self.helpers.append(self._make_helper(it, g, ids))
                g.local = g.ranks.index(self.rank)
                if g.sends_prefix():
                    rows[id(g)] = self.s.req_to_token_pool.req_to_token[self.helpers[-1].kv.req_pool_idx]
        move(self.helpers, self.helper_list)
        plan = SegPlan(groups=[g for _, g in self.groups], rank=self.rank, world=self.world, side=self.side)
        mix_dcp_exchange.set_current(plan)
        if self.side:
            mix_dcp_exchange.send_prefix(plan, self.s.tp_worker.model_runner.token_to_kv_pool, rows)

    def _prefix_slots(self, req: "Req") -> torch.Tensor:
        """The owner's KV slots of [0, prefix_len): its row for a later chunk, else its tree match."""
        if req.kv.holds_kv:
            return self.s.req_to_token_pool.req_to_token[req.kv.req_pool_idx, : req.prefix_len]
        if req.prefix_len == 0:
            return torch.empty(0, dtype=torch.int64, device=self.s.token_to_kv_pool_allocator.device)
        return self.s.tree_cache.prefix_device_indices(req)

    def _exchange_ids(self) -> Dict[Tuple[int, int], List[int]]:
        """Owners send the token ids of every helper segment and the HIST before it (CPU all-to-all)."""
        send = [[] for _ in range(self.world)]
        recv_n = [0] * self.world
        for it, g in self.groups:
            for k, r in enumerate(g.ranks[:-1]):
                s, e = max(0, g.bounds[k] - HIST), g.bounds[k + 1]
                if it.owner == self.rank:
                    send[r].extend(self.reported[it.rid].full_untruncated_fill_ids[s:e])
                if r == self.rank:
                    recv_n[it.owner] += e - s
        inp = torch.tensor([x for part in send for x in part], dtype=torch.int64)
        out = torch.empty(sum(recv_n), dtype=torch.int64)
        dist.all_to_all_single(out, inp, recv_n, [len(p) for p in send], group=self.cpu_group)
        got = out.tolist()
        offs = [sum(recv_n[:r]) for r in range(self.world)]
        ids = {}
        for it, g in self.groups:
            for k, r in enumerate(g.ranks[:-1]):
                if r == self.rank:
                    n = g.bounds[k + 1] - max(0, g.bounds[k] - HIST)
                    ids[(it.rid, k)] = got[offs[it.owner]:offs[it.owner] + n]
                    offs[it.owner] += n
        return ids

    # ---- helpers ----------------------------------------------------------------------------------------------------

    def _make_helper(self, it: Item, g: SegGroup, ids) -> "Req":
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        k = g.ranks.index(self.rank)
        s, e = g.bounds[k], g.bounds[k + 1]
        fill = array("q", bytes(8 * max(0, s - HIST)))
        fill.extend(ids[(it.rid, k)])
        assert len(fill) == e, (len(fill), s, e)
        req = Req(rid=f"mix_dcp-{it.rid}-r{self.rank}", origin_input_text="", origin_input_ids=fill,
                  sampling_params=SamplingParams(temperature=0, max_new_tokens=1))
        req.full_untruncated_fill_ids = req.origin_input_ids
        req.logprob_start_len = -1
        req.skip_radix_cache_insert = True
        req.mix_dcp_rid = it.rid
        self._alloc_prefix(req, s)
        req.extend_end = e
        return req

    def _alloc_prefix(self, req: "Req", s: int) -> None:
        """Bind the helper's row with [0, s) allocated: full pages for all of it, window pages only for the last page,
        which the exchanges fill."""
        from sglang.srt.mem_cache.common import evict_from_tree_cache
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        req.prefix_len = s
        if s == 0:
            return
        sch = self.s
        alloc = sch.token_to_kv_pool_allocator
        storage = kv_storage_of(sch.req_to_token_pool, alloc)
        if storage.acquire([req]) is None:
            raise RuntimeError("mix_dcp: no free request row for a helper segment")
        dev = alloc.device
        cpu = lambda v: torch.tensor([v], dtype=torch.int64)
        names = alloc.window_pool_names()
        loc = storage.take_extend(
            rows=torch.tensor([req.kv.req_pool_idx], dtype=torch.int64, device=dev),
            prefix_lens=cpu(0).to(dev), prefix_lens_cpu=cpu(0), seq_lens=cpu(s).to(dev), seq_lens_cpu=cpu(s),
            last_loc=cpu(-1).to(dev), num_tokens=s,
            make_room=lambda n: evict_from_tree_cache(sch.tree_cache, n),
            window_tails={name: self.page for name in names} if names else None,
            tree_cache=sch.tree_cache)
        if loc is None:
            raise RuntimeError(f"mix_dcp: out of KV pages for a helper prefix of {s} tokens")
        sch.req_to_token_pool.write((req.kv.req_pool_idx, slice(0, s)), loc)
        req.kv.set_row_len(s)
        for name in names:
            req.kv.set_evicted_seqlen(name, s - self.page)

    def _free_helper(self, req: "Req") -> None:
        from sglang.srt.mem_cache.common import release_kv_cache

        self.helper_list._leave([req])
        if req.kv.holds_kv:
            release_kv_cache(req, self.s.tree_cache, checkpoint=False)

    # ---- batch ------------------------------------------------------------------------------------------------------

    def attach(self, batch: Optional["ScheduleBatch"]) -> None:
        """After prepare_for_extend: cut each split owner's row to its last segment, and give the batch this rank's
        view of the plan."""
        if not self.groups or batch is None:
            return
        pos = {id(r): i for i, r in enumerate(batch.reqs)}
        for it, g in self.groups:
            if it.owner == self.rank:
                g.batch_idx = pos[id(self.owned[it.rid])]
                _cut_rows(batch, g.batch_idx, g.bounds[-2] - g.bounds[0])
            elif self.rank in it.helpers:
                g.batch_idx = next(i for i, r in enumerate(batch.reqs)
                                   if getattr(r, "mix_dcp_rid", None) == it.rid and r in self.helper_list)
        batch.mix_dcp = SegPlan(groups=[g for _, g in self.groups], rank=self.rank, world=self.world, side=self.side)
        mix_dcp_exchange.set_current(batch.mix_dcp)

    def complete(self, batch: Optional["ScheduleBatch"], can_help: bool = True) -> Optional["ScheduleBatch"]:
        """End of batch building on every rank: sync if the prefill path returned before it, and run the helper
        segments this rank was given as a batch of their own when it admitted nothing."""
        if not self.synced:
            assert batch is None, "prefill batch built without a mix_dcp sync"
            self.apply(None, [], [], can_help)
        if batch is not None or not self.helpers:
            return batch
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.managers.scheduler_components.metrics_reporter import PrefillStats
        from sglang.srt.observability.metrics_collector import QueueCount

        s = self.s
        new_batch = ScheduleBatch.init_new(self.helpers, s.req_to_token_pool, s.token_to_kv_pool_allocator,
                                           s.tree_cache, s.model_config, s.enable_overlap, s.spec_algorithm)
        new_batch.contains_last_prefill_chunk = True
        new_batch.prepare_for_extend()
        self.attach(new_batch)
        new_batch.prefill_stats = PrefillStats(log_input_tokens=0, log_hit_tokens=0, new_token_ratio=0.0,
                                               num_running_reqs=QueueCount(), num_new_seqs=0)
        return new_batch

    def before_result(self, batch: "ScheduleBatch", result=None) -> None:
        """After the forward, before the result is processed: the helper segments leave the batch and the result and
        give their KV back; the window rows a split owner holds below the window that ends its prefix were never
        written, so they are freed and its window cursor moves past them."""
        if batch.mix_dcp is None:
            return
        self._drop_helpers(batch, result)
        alloc = self.s.token_to_kv_pool_allocator
        names = alloc.window_pool_names()
        for it, g in self.groups:
            if it.owner != self.rank:
                continue
            req = self.owned[it.rid]
            hi = g.bounds[-2] - self.page
            row = self.s.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
            for name in names:
                lo = max(req.kv.window_dead_lo(self.page), req.kv.get_evicted_seqlen(name))
                if hi <= lo:
                    continue
                ids = row[lo:hi].to(torch.int64)
                if hasattr(alloc, "free_window_segment"):
                    alloc.free_window_segment(name, ids, start_pos=lo)
                else:
                    alloc.free_swa_segment(ids, start_pos=lo)
                req.kv.set_evicted_seqlen(name, hi)

    def after_result(self, batch: "ScheduleBatch") -> None:
        mix_dcp_exchange.set_current(None)
        batch.mix_dcp = None

    def skip_early_send(self, req: "Req") -> bool:
        return req in self.helper_list

    def _drop_helpers(self, batch: "ScheduleBatch", result) -> None:
        if not self.helpers:
            return
        helpers = {id(r) for r in self.helpers}
        n = len(batch.reqs)
        keep = [i for i, r in enumerate(batch.reqs) if id(r) not in helpers]
        assert keep == list(range(len(keep))), "mix_dcp: helper segments come last in a batch"
        for req in self.helpers:
            self._free_helper(req)
        self.helpers = []
        batch.filter_batch(keep_indices=keep)
        if result is not None:
            _trim_rows(result, n, len(keep))
            _trim_rows(getattr(result, "logits_output", None), n, len(keep))


def _cut_rows(batch: "ScheduleBatch", i: int, rows: int) -> None:
    """Drop the first ``rows`` extend tokens of request ``i`` from a prepared extend batch: their KV slots stay in the
    request's row as prefix, which the exchanges fill."""
    from sglang.srt.managers.schedule_batch import compute_extend_logprob_start_len

    if rows <= 0:
        return
    assert batch.input_embeds is None and batch.replace_embeds is None
    off = sum(batch.extend_lens[:i])
    ids = batch.prefill_input_ids_cpu
    kept = torch.cat([ids[:off], ids[off + rows:]])
    batch.prefill_input_ids_cpu = kept.pin_memory() if ids.is_pinned() else kept
    loc = batch.out_cache_loc
    batch.out_cache_loc = torch.cat([loc[:off], loc[off + rows:]])
    req = batch.reqs[i]
    if batch.return_logprob:
        assert batch.extend_lens[i] == batch.extend_logprob_start_lens[i], "mix_dcp: a split request has input logprobs"
    batch.prefix_lens[i] += rows
    batch.extend_lens[i] -= rows
    batch.extend_num_tokens -= rows
    batch.extend_logprob_start_lens[i] = compute_extend_logprob_start_len(
        logprob_start_len=req.logprob_start_len, prefix_len=batch.prefix_lens[i], extend_len=batch.extend_lens[i],
        full_untruncated_fill_len=len(req.full_untruncated_fill_ids))


def _trim_rows(obj, n: int, k: int) -> None:
    """Keep the first k per-request rows of every field of ``obj`` that has n of them."""
    if obj is None or k == n:
        return
    fields = getattr(obj, "__dataclass_fields__", None) or vars(obj)
    for name in fields:
        value = getattr(obj, name, None)
        if isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == n:
            setattr(obj, name, value[:k])
        elif isinstance(value, list) and len(value) == n:
            setattr(obj, name, value[:k])
