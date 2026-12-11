# Optimization ledger: opt-meta, Muse Glimmer 30B

Row `muse-glimmer-30b-sft-lora-1gpu` on one H200 (Modal). Profiles come from `competition/modal_profile.py`, one
launch per point. They locate time; they are not results. Results come only from `compare.py run` at 3 or more
repeats.

## Base profile (base_commit 70cd62be, 2026-12-08)

| Point | Tokens/s/GPU | Peak allocated | Step |
|---|---:|---:|---:|
| 4096x1 | 2,376 | 71.2 GiB | 1.98 s |
| 16384x1 | 2,464 | 111.8 GiB | 6.95 s |

GPU time of one 4096x1 step, from the trace: matrix multiplies 896 ms, elementwise kernels 533 ms, FA3 55 ms, LoRA
dropout 44 ms, reductions 33 ms, loss softmax 6.5 ms. Inside `Optimizer.step` the GPU is busy 13 ms of a 237 ms
span: 728 single-tensor AdamWBF16 launches.

## Changes

| # | Change | Files | Status | Evidence |
|---|---|---|---|---|
| 1 | AdamWBF16 multi-tensor launch on sm_90 | `halo/optimizers/adamw_bf16.py` | committed (5f73f8ce); tests pass on H200:2; one launch +3.6% at 4096x1, `compare.py run` pending | sections below |
| 2 | Chunked head loss with Liger off | `halo/trainers/sft.py` (sensitive path) | proposed, awaiting approval | memory only: 16384x1 peaks at 111.8 of 141 GiB |
| 3 | Muse Glimmer norms on torch's fused `F.rms_norm` | `halo/models/families/muse_glimmer.py` | committed; GPU test passes on H200; one launch +13.0% over base at 4k (#1 and #3), compare.py run pending | sections below |
| 6 | Centered norm on Halo's Triton `grouped_rms_norm`, with no fp32 copies of the input or weight | `halo/models/families/muse_glimmer.py`, `competition/modal_profile.py` | committed; GPU test passes on H200; one launch 2,871 tok/s at 4k | section below |
| 7 | LoRA scale and add as `addmm_(alpha=scaling)` on the B GEMM | none | dropped | 1.246 ms against peft's 1.220 ms forward and backward at 4096x6656, rank 64; error vs fp64 equal |
| 8 | Selective recompute: the last layers that fit keep their frozen-weight GEMM outputs, so the recompute skips them; `gradient_checkpointing: true` stays | `halo/models/families/muse_glimmer.py`, `competition/modal_profile.py` (env pass-through) | committed; GPU test passes on H200; `compare.py run` 3 repeats, 1k to 16k at batch 1: +24.1% geomean vs base 70cd62be, 1k slower (`halo-runs:compare/sel-vs-base-1k-16k-b`) | section below |
| 5 | q/k norm, q scale and RoPE in one Triton kernel a direction (`HALO_MUSE_GLIMMER_FUSED_QK=0` leaves upstream) | `halo/kernels/qk_norm_rope.py`, `halo/models/families/muse_glimmer.py`, `tests/gpu/models/test_muse_glimmer_qk_norm_rope.py` | uncommitted; GPU test and selective-recompute test pass on H200; one launch +1.2% at 4k (3,738 vs 3,693) | section below |
| 4 | LoRA dropout | none | dropped | its masks come from the RNG, so changing it changes what is trained |

## #1 on H200:2 (2026-12-08)

- `tests/gpu/optimizers/test_adamw_bf16_fused.py` (torchrun, 2 GPUs): pass. The fused launch matches one tensor per
  launch bit for bit, and FSDP2 shards, resume and the device step skip all match too.
- `tests/gpu/optimizers/test_adamw_bf16.py`: pass. `pytest tests/cpu/optimizers/test_adamw_bf16_fused_launch.py
  tests/cpu/optimizers/test_device_step_skip.py`: 54 passed.
- The test's own timings on H200, fused against one tensor per launch (GPU ms per step): Qwen3-8B shards at FSDP8,
  4.00 against 4.69; at FSDP64, 0.60 against 1.53; 180 layers at FSDP32, 4.41 against 69.3 (host-bound). Host ms
  per step for 400 parameters: 4.28 against 12.76.

## #1 on the row, 4096x1, one launch per side (2026-12-08)

| | Base 70cd62be | Head 5f73f8ce |
|---|---:|---:|
| Tokens/s/GPU (`compare.py measure`) | 2,376 | 2,462 |
| Peak allocated | 71.2 GiB | 71.2 GiB |
| Step-1 loss | 1.06814 | 1.06814 |
| Batch digests | b9797a68 | b9797a68 |
| Step 25 loss | 0.85500 | 0.86147 |
| Profiled step | 1,979 ms | 1,750 ms |
| `Optimizer.step` span, launches, GPU busy | 237 ms, 728, 13.2 ms | 17.7 ms, 3, 1.5 ms |

The profiler's per-launch cost exaggerates the gap: unprofiled, the step falls from 1.724 s to 1.664 s (60 ms), not
the 229 ms the profiled steps show. The step-25 losses differ by 0.8%, which falls inside the kit's bf16 run-to-run
bands (`judging.py`), as the bit-identical optimizer leaves only kernel nondeterminism. Next: `compare.py run` at
three repeats over 1k to 16k; the gain should be largest at 1k and 2k, where the step is shortest.

## #3 on H200 (2026-12-09)

`tests/gpu/models/test_muse_glimmer_norms.py`, at width 6656 in bf16, 4,096 tokens, forward and backward:

| Norm | Upstream | `F.rms_norm` | Output differs from upstream | Error against fp64, both sides |
|---|---:|---:|---:|---:|
| Centered, weight frozen | 1.166 ms | 0.495 ms | 3.9e-6 of elements | 1.660e-3 |
| Centered, weight trained | 1.290 ms | 0.559 ms | 4.0e-6 | 1.660e-3 |
| q norm (head_dim 128) | 0.733 ms | 0.320 ms | 0 | 1.662e-3 |
| Final norm (scaled) | 1.279 ms | 0.556 ms | 4.1e-6 | 1.660e-3 |

Not bit-identical: both round an fp32 result once, but sum in different orders, so an element at a rounding midpoint
can land one bf16 step away. The error against fp64 is equal to four digits on every output and gradient.
`torch.compile` ran the centered norm in 0.218 ms but skipped the rounding between the q norm and its x3.87, changing
26% of q's values, so it was not used.

Also run: ruff, `tests/cpu/models/test_muse_glimmer_norm_patches.py`, `tests/cpu/models/test_muse_glimmer_support.py`
(28 of 29 on a GPU host; `test_tp2_on_the_toolkit_plan_reproduces_the_unsharded_composite` fails there with the patch
off too, a cuda/cpu device mix in the test, and passes on a CPU-only host), `scripts/docs/check_links.sh`.

## #1 and #3 on the row (2026-12-09)

One `compare.py measure` launch each, from a clean clone of `b7cb27e1` (`--tag head-b7cb27e1`); single launches, not results.

| Point | Base | #1 | #1 and #3 | Peak allocated | Step-1 loss | Step-25 loss | Batch digests |
|---|---:|---:|---:|---:|---:|---:|---|
| 4096x1 | 2,376 tok/s | 2,462 | 2,685 | 71.2 GiB, as base | 1.06877 (base 1.06814) | 0.85671 (base 0.85500) | b9797a68, as base |
| 16384x1 | not measured | not measured | 2,721 | 111.8 GiB | 0.88282 | 0.96109 | 74e1ec68 |

The step-1 loss moves 0.06% from the base's, from the norms' one-rounding differences; whether that sits inside the
kit's step-1 band needs the base's repeats, which `compare.py run` takes.

## #6 on the row (2026-12-09)

`_centered_norm_forward` calls `grouped_rms_norm` with one stream: `x * rstd * (1 + w)` in fp32, one rounding, no
`x.float()`, `1 + w` or `type_as` copies. `tests/gpu/models/test_muse_glimmer_norms.py` passes on an H200 (run it with
`modal run competition/modal_profile.py::test`).

| Centered norm, forward and backward | F.rms_norm (#3) | #6 | Elements differing | Error vs fp64 |
|---|---:|---:|---:|---:|
| Weight frozen | 1.170 ms | 0.181 ms | at most 1.3e-5 | equal to upstream's |
| Weight trained | 1.295 ms | 0.532 ms | at most 1.3e-5 | equal to upstream's |

One `modal_profile.py::main` launch (`--tag fused-norm`) at 4096x1: 2,871 tok/s against 2,685 with #1 and #3, peak
71.2 GiB as before. A single launch, not a result; the 2,685 came from another session.

## #8 selective recompute on the row (2026-12-09)

The checkpoint runs non-reentrant, so the layer's `_gradient_checkpointing_func` gets a `context_fn` that marks `aten.mm`
outputs of frozen weights MUST_SAVE and recomputes everything else (LoRA GEMMs, dropout, norms). The config is the row's
own. The count of saving layers (the last ones, whose backward comes first) is sized at layer 0 of each forward: layers
such that allocated + 3.3 MiB per token + the saved bytes stay under 90% of the device. `HALO_MUSE_GLIMMER_SAVE_LAYERS=n`
forces a count (0 = full checkpointing). One launch each on an H200, `compare.py measure` via `modal_profile.py`, head
3e9264a7 plus this change; single launches, not results.

| Point | Layers saved | No saving, tok/s | Selective, tok/s | Peak allocated, off to on | Step-1 loss |
|---|---:|---:|---:|---|---|
| 4096x1 | 52 | 2,911 | 3,693 (+26.9%) | 71.2 to 95.8 GiB | 1.06784, identical |
| 8192x1 | auto | 2,976 | 3,594 (+20.8%) | 84.7 to 126.3 GiB | 1.00453, identical |
| 16384x1 | auto | 2,932 | 3,052 (+4.1%) | 111.8 to 126.9 GiB | 0.88237, identical |

At 4k, 20 layers saved gave 3,161 tok/s at 80.7 GiB and 52 gave 3,689 at 95.8. Reserved memory at 16k reached 134.7 GiB of 141,
so the margin is thin. Last losses differ in the third digit between launches, as in the earlier kernel-nondeterminism
note. `tests/gpu/models/test_muse_glimmer_selective_recompute.py` passes on an H200 (`modal run competition/modal_profile.py::test
--path <it>`): outputs and gradients bit for bit equal to full checkpointing with dropout, exactly the frozen multiplies
recomputed once fewer (14 to 12 on the toy, 9 to 7 on a real layer's MLP), the layer's hook wraps and honors
`HALO_MUSE_GLIMMER_SAVE_LAYERS=0`, and the count follows the budget. Open: the `compare.py run` result, and what the
32k and largest-batch points do to the 90% bound.

### #8 `compare.py run`, 3 repeats, batch 1, head 3e9264a7 + #8 vs base 70cd62be (2026-12-10)

| point | base tok/s | head tok/s | speedup | base GiB | head GiB |
|---|---|---|---|---|---|
| 1k | 1,518.0 | 1,287.9 | 0.848 | 61.1 | 67.2 |
| 2k | 2,116.9 | 2,561.9 | 1.210 | 64.4 | 76.7 |
| 4k | 2,356.4 | 3,674.1 | 1.559 | 71.2 | 95.8 |
| 8k | 2,432.7 | 3,605.4 | 1.482 | 84.7 | 126.3 |
| 16k | 2,426.1 | 3,005.9 | 1.239 | 111.8 | 126.9 |

Geometric mean 1.241 (+24.1%). All loss, digest and order checks ok. This is the whole stack (earlier norm and optimizer work plus #8) against base, not #8 alone. The 1k point is slower than base and unexplained; not yet isolated (try `HALO_MUSE_GLIMMER_SAVE_LAYERS=0` at 1k). 32k and the largest-batch points are not measured, so there is no result block yet.

## #5 q/k norm, scale and RoPE (2026-12-10)

`qk_norm_rope` replaces upstream's norm, `* qk_scale_factor` and `apply_rotary_pos_emb` for q and k with one launch each
way. The forward rounds to bf16 after the norm, the scale, each RoPE product and their sum, through an opaque PTX
`cvt` (Triton's own `.to(bf16).to(f32)` was folded into an fma and changed 23% of elements by a bf16 step). NoPE layers,
a cache, a non-bf16 dtype and a rotary width other than `head_dim` take upstream's forward.

`tests/gpu/models/test_muse_glimmer_qk_norm_rope.py` on an H200 (4096 tokens, 32 heads, head_dim 128): output differs from
upstream in 2.6e-6 of elements (one bf16 step, from the norm's sum order); error against fp64 is 3.400e-3 on both sides
for q and 2.897e-3 for k; the input gradient's is 1.66e-3 against upstream's 3.39e-3 (upstream rounds each backward op);
1.472 ms to 0.262 ms forward and backward. One `modal_profile.py::main` launch (`--tag fused-qk`) at 4096x1 on top of #8:
3,738 tok/s against 3,693, peak 95.8 GiB as before, step-1 loss 1.06825 against 1.06784. A single launch, not a result;
the end-to-end gain is small because the elementwise time is mostly outside the q/k path.

## Final `compare.py run`, head 0a481595 against base 70cd62be (2026-12-11)

One Modal H200, 3 repeats a side, the row's whole sweep (`halo-runs:compare/final-0a481595`; `result.json`, `report.txt` and `run.txt` are in `competition/results/`). Geometric mean over the 9 points that fit: 1.262 (+26.2%), every check ok. 32k does not fit for either side. 1k at batch 1 is 0.863 of base.

A first run, `final-99675ebd`, stopped at 1k, batch 16 on the head: `qk_norm_rope` read a shared `[1, S, D]` rotary table at row `b * S + s`, past its end for batch above 1. Fixed in 0a481595 with a modulo on the row and a shape check; `check_shared_table_batch` fails on the old kernel and passes on the new.
