# DSpark Auto Budget

Auto Budget selects a verification budget using the confidence head and measured
whole-step costs. It changes how many draft tokens are verified, while retaining
the existing DSpark draft block and acceptance algorithm. It is disabled by
default and does not change model weights.

## Enable fitted budgeting on CUDA attention-DP decode

The attention-DP path requires TP = attention-DP, attention-TP = 1, CP = 1,
PP = 1, overlap scheduling, compact verification, and a trained confidence head.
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
when that identity differs. It is a restart aid, not a model checkpoint.

Initially, the policy measures different verification widths. The fitted model
becomes eligible only after at least 64 settled observations spanning at least
three graph tiers and with a positive per-token cost. Measured cells price
themselves; the fit estimates unmeasured batch sizes and tiers. Low-load batches
below the configured minimum keep full-block verification.

Attention-DP ranks exchange timing and batch metadata, gather confidence survival
probabilities, and use one source-rank budget decision with a common graph tier.
Idle ranks participate. Mixed prefill/decode batches or shapes outside the
captured grid use the existing fallback path. Samples are associated by step and
priced using the slowest rank's completed timing.

## Controls

| Variable | Default | Purpose |
|---|---|---|
| `SGLANG_DSPARK_LIVE_COST_PATH` | Empty | Enables live costs when nonempty. |
| `SGLANG_DSPARK_LIVE_COST_MODEL` | `cells` | `cells` calibrates each batch/context/width; `fit` shares a fitted model. Attention-DP requires `fit`. |
| `SGLANG_DSPARK_LIVE_COST_OVERLAP` | `0` | Explicitly permits live costs with overlap scheduling. |
| `SGLANG_DSPARK_LIVE_COST_MIN_BATCH_SIZE` | `0` | Minimum local batch maximum across DP ranks for calibration/budgeting. |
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

These host tests do not validate CUDA graph replay, model accuracy, or serving
performance. A new native integration must pass GPU service validation before
replacing an existing deployment; historical measurements of a runtime patch
are not measurements of this branch.

## Port provenance

Ported from the `dynamic-dspark.patch` package in MaaS Recipe 02, as reviewed in
MAAS !74 at source commit `44521fd4d7ba18452cc7b7aec1a7dd5e00bb3ce9`.
The package labels its algorithm source as
`72a7ee3b30d47b2ab2e59f8100cb5d99b52d7336`; that object was not available in
this SGLang fork during the port, so the checked-in patch is the source artifact.

This port excludes the package's `DPBENCH_*` and shadow-tree diagnostics and
replaces its `MAAS_BENCH_COMPACT_PD_DECODE` escape hatch with the opt-in
`SGLANG_DSPARK_ENABLE_COMPACT_PD_DECODE` variable. Deployment scripts must set the
new variable when switching from the runtime patch to this native integration.
