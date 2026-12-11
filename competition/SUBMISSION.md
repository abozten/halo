# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @abozten
- Branch of the public fork that holds the final code: work

## What changed and why

AdamWBF16 now steps 256 bf16 parameters per launch on Hopper (`halo/optimizers/adamw_bf16.py`), where the base launched once per tensor. Muse Glimmer's norms run on fused kernels, and its q/k norm, scale and RoPE are one Triton launch each way (`halo/kernels/qk_norm_rope.py`, `halo/models/families/muse_glimmer.py`). Selective recompute keeps the frozen-weight GEMM outputs of the last layers that fit in memory, so the checkpointed backward skips them. The optimizer step and selective recompute match the base bit for bit; the kernels differ from upstream by one bf16 step in a few elements. Step time falls because the step spends less time in optimizer launches, elementwise kernels and recomputed GEMMs, at the price of more peak memory.

## Result

Tokens per second per GPU, geometric mean over the row's points, one H200, base `70cd62be` against head `0a481595`, 3 interleaved repeats a side, seed 42, 25 steps: 2,301.6 to 2,904.9, +26.2%. Every check passed on every repeat. The 32k points do not fit on an H200 for either side and are not measured.

| Point | Base tokens/s/GPU | Head tokens/s/GPU |
|---|---:|---:|
| seq 1k, batch 1 | 1,496.0 | 1,291.3 |
| seq 1k, largest batch that fits (16) | 2,561.7 | 3,278.0 |
| seq 2k, batch 1 | 2,107.6 | 2,565.8 |
| seq 2k, largest batch that fits (8) | 2,539.1 | 3,223.2 |
| seq 4k, batch 1 | 2,359.9 | 3,770.3 |
| seq 4k, largest batch that fits (5) | 2,518.9 | 3,091.5 |
| seq 8k, batch 1 | 2,441.5 | 3,711.5 |
| seq 8k, largest batch that fits (2) | 2,488.0 | 3,150.3 |
| seq 16k, batch 1 | 2,447.5 | 3,087.1 |
| seq 16k, largest batch that fits (1) | 2,447.5 | 3,087.1 |

The 1k, batch 1 point is slower than base. The 16k largest batch is the same launch as 16k, batch 1.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1 --out /tmp/halo-measure
```

One GPU, measured on an H200, about 1.4 minutes for one launch.

## What it builds on

Nothing.

## Limits

Selective recompute raises peak memory at every batch-1 point (to 126.9 GiB of 141 at 16k), so there is little headroom. The 1k, batch 1 point is slower and the cause is not found. The norm and q/k kernels fit Muse Glimmer only. Not tested: B200, B300, more than one GPU, online GRPO, sequences of 32k and more.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @abozten, 2026-12-06
