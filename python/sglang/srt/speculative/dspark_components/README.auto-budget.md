# DSpark Auto Budget

Auto Budget selects a verification budget using the confidence head and measured
whole-step costs. It changes how many draft tokens are verified, while retaining
the existing DSpark draft block and acceptance algorithm. It is disabled by
default and does not change model weights.

## Enable fitted budgeting on CUDA attention-DP decode

The attention-DP path requires TP = attention-DP, attention-TP = 1, CP = 1,
PP = 1, synchronized MLP token counts, overlap scheduling, compact verification,
and draft confidence estimates.
Use the same speculative block size and compatible target/draft KV layout on
both sides of a disaggregated deployment.

Set these variables on the **decode workers** before starting SGLang:

```bash
export SGLANG_RAGGED_VERIFY_MODE=compact
export SGLANG_DSPARK_LIVE_COST_PATH="$CACHE_DIR/dspark-auto-budget.json"
export SGLANG_DSPARK_LIVE_COST_MODEL=fit
export SGLANG_DSPARK_LIVE_COST_OVERLAP=1
export SGLANG_DSPARK_LIVE_COST_MIN_BATCH_SIZE=12
# Required for compact DeepSeek-V4.1 PD decode with Mooncake.
export SGLANG_DSPARK_ENABLE_COMPACT_PD_DECODE=1
```

`CACHE_DIR` must be a writable directory for this deployment's cost history.
The path should be distinct for deployments with different hardware, source, or
model configurations. The cache includes a configuration identity and is ignored
when that identity differs. Unreadable or invalid histories are skipped. If a
write fails, the worker logs a warning and continues with its in-memory history.

Initially, the policy measures different verification widths. The fitted model
becomes eligible only after at least 64 settled observations spanning at least
three graph tiers and with a positive per-token cost. Measured cells price
themselves. The fit estimates unmeasured batch sizes and tiers. Low-load batches
below the configured minimum keep full-block verification.

Attention-DP ranks exchange timing and batch metadata, gather confidence survival
probabilities, and use one source-rank budget decision with a common graph tier.
Idle ranks participate. Mixed prefill/decode batches or shapes outside the
captured grid use the existing fallback path. Samples are associated by step and
priced using the slowest rank's completed timing.

## Migrating MaaS Recipe 02

Build both images from the same revision of `deepseek-base-optimization`
containing this change. Pin their digests and verify the embedded SGLang
commit on both workers. Remove the old image-specific Python patches and
their checksum checks, including `dynamic-dspark.patch`. Keep the separate
FlashInfer PCIe tuning data. Replace the overlay log check with the native
startup message `DSpark fitted DP cost enabled (ranks=8, gamma=5, min local batch=12)`.

Keep `--speculative-algorithm DSPARK --speculative-dspark-block-size 5` on
both workers. Prefill stays in static mode. For the eight-rank Mooncake
decode worker, add these Recipe 02 settings to the variables above.

```bash
export SGLANG_DSPARK_ENABLE_DP_TAIL_PROTECTION=1
export SGLANG_DSPARK_ENABLE_DP_PRICED_HEADER_FUSION=0
export SGLANG_RAGGED_VERIFY_EXTRA_TIERS=4,8,16,20,28,32,36,40,44,52,56,64,80,88,100,112,128,160,176
```

Check a low-load request, then hold the busiest rank at 12 or more requests
long enough to fit costs. Confirm that `policy_observations` in the cache
includes `priced` steps, drain the queues, and verify another request.
A single-request smoke test only exercises the full-width fallback.
To revert to static verification, unset the live cost path and extra tiers,
set `SGLANG_RAGGED_VERIFY_MODE=static`, and restart decode.

## Controls

| Variable | Default | Purpose |
|---|---|---|
| `SGLANG_DSPARK_LIVE_COST_PATH` | Empty | Enables live costs when nonempty. |
| `SGLANG_DSPARK_LIVE_COST_MODEL` | `cells` | `cells` calibrates each batch/context/width. `fit` shares a fitted model. Attention-DP requires `fit`. |
| `SGLANG_DSPARK_LIVE_COST_OVERLAP` | `0` | Explicitly permits live costs with overlap scheduling. |
| `SGLANG_DSPARK_LIVE_COST_MIN_BATCH_SIZE` | `0` | Minimum batch size on the busiest rank for calibration and budgeting. |
| `SGLANG_DSPARK_ENABLE_COMPACT_PD_DECODE` | `0` | Opts DeepSeek-V4.1 Mooncake attention-DP decode into compact verification. |
| `SGLANG_RAGGED_VERIFY_EXTRA_TIERS` | Empty | Additional compact graph token counts, below the existing maximum. Capturing more tiers uses additional GPU memory. |
| `SGLANG_DSPARK_ENABLE_DP_PRICED_HEADER_FUSION` | `0` | Reuses the final scheduler gather for priced-step metadata. |
| `SGLANG_DSPARK_ENABLE_DP_TAIL_PROTECTION` | `0` | Prioritizes the first two draft positions of slow-progress requests. |
| `SGLANG_DSPARK_DP_TAIL_MIN_CAP_HITS` | `0` | Optional 0–8 cap-hit threshold within the last eight verifications for tail protection. |

With attention-DP disabled, the live cost adapter also supports TP-only PP1
calibration. The `cells` model requires three samples at every uniform width,
including root-only verification, within the batch/context bin before budgeting.

## Validation scope

The registered CPU tests cover fitted costs, cache identity, tier selection,
fallbacks, and a real two-process Gloo exchange with an idle rank. A registered
CUDA test compares priority scheduling against its Torch reference.

Before changing a deployment, validate graph replay, model accuracy, and
serving performance on its actual worker topology, including KV transfer
between prefill and decode.

## Port provenance

Ported from the `dynamic-dspark.patch` package in MaaS Recipe 02, as reviewed in
MAAS !74 at source commit `44521fd4d7ba18452cc7b7aec1a7dd5e00bb3ce9`.
The package labels its algorithm source as
`72a7ee3b30d47b2ab2e59f8100cb5d99b52d7336`. The checked-in patch is the
source artifact for this port.

This port excludes the package's `DPBENCH_*` and shadow-tree diagnostics and
replaces its `MAAS_BENCH_COMPACT_PD_DECODE` escape hatch with the opt-in
`SGLANG_DSPARK_ENABLE_COMPACT_PD_DECODE` variable. Deployment scripts must set the
new variable when switching from the runtime patch to this native integration.
