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
| 1 | AdamWBF16 multi-tensor launch on sm_90 | `halo/optimizers/adamw_bf16.py` | committed, not yet verified on H200 | the 237 ms optimizer span above |
| 2 | Chunked head loss with Liger off | `halo/trainers/sft.py` (sensitive path) | proposed, awaiting approval | memory only: 16384x1 peaks at 111.8 of 141 GiB |
| 3 | Fused sandwich norms, q/k norm and scale, RoPE | not started | open | 533 ms of elementwise kernels per 4096x1 step |
| 4 | LoRA dropout | none | dropped | its masks come from the RNG, so changing it changes what is trained |

## To verify for #1

- `torchrun --nproc_per_node=2 tests/gpu/optimizers/test_adamw_bf16_fused.py` on H200:2: the fused launch matches
  one tensor per launch bit for bit.
- `pytest tests/cpu/optimizers/test_adamw_bf16_fused_launch.py` in the image.
- The optimizer span in a new 4096x1 profile, then `compare.py run` at 1k to 16k.
