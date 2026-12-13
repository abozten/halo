---
title: Muse Glimmer 30B LoRA SFT, 26% faster on one H200
emoji: ⚡
sdk: static
---

# Muse Glimmer 30B LoRA SFT: fused optimizer, norms and q/k RoPE, and selective recompute

Submission to the White Circle Halo Competition, track `opt-meta`, category `sft-step-time`.
Team lead: @abozten. Code: branch `work` of https://github.com/abozten/halo.

## What I did and why

The reference row `muse-glimmer-30b-sft-lora-1gpu` (Muse Glimmer 30B, LoRA SFT, one H200) spends its step on three
avoidable things, found by profiling the base (`70cd62be`) at 4k and 16k:

- **Optimizer launches.** `AdamWBF16` launched once per tensor: 728 launches, about 220 ms of GPU idle per 4k step.
  It now steps 256 bf16 parameters per launch on Hopper (728 launches to 3). Bit-identical to the base.
- **Elementwise kernels (34% of GPU busy time).** The q/k, centered and final norms run on fused kernels, and q/k
  norm, scale and RoPE are one Triton launch each way (`halo/kernels/qk_norm_rope.py`).
  They differ from upstream by one bf16 step in about 1e-5 of elements.
- **Recomputed GEMMs (56%).** Selective recompute keeps the frozen-weight GEMM outputs of the last layers that fit in
  memory, so the checkpointed backward skips them. Matches full checkpointing bit for bit. Costs peak memory.

## Method

Every change was profiled first (`competition/modal_profile.py`, one launch per point) and kept only if a
`compare.py run` showed it helped. Two ideas were dropped after measuring: a fused LoRA scale-and-add (no faster than
peft) and changing LoRA dropout (its masks come from the RNG, so it changes what is trained). The full log is
`competition/LEDGER.md`.

## Results

Tokens/s/GPU, geometric mean over the row's points, one H200, base `70cd62be` against head `0a481595`, 3 interleaved
repeats a side, seed 42, 25 steps: **2,301.6 to 2,904.9 (+26.2%)**. Every check passed on every repeat.

| Point | Base | Head |
|---|---:|---:|
| seq 1k, batch 1 | 1,496.0 | 1,291.3 |
| seq 1k, batch 16 | 2,561.7 | 3,278.0 |
| seq 2k, batch 1 | 2,107.6 | 2,565.8 |
| seq 2k, batch 8 | 2,539.1 | 3,223.2 |
| seq 4k, batch 1 | 2,359.9 | 3,770.3 |
| seq 4k, batch 5 | 2,518.9 | 3,091.5 |
| seq 8k, batch 1 | 2,441.5 | 3,711.5 |
| seq 8k, batch 2 | 2,488.0 | 3,150.3 |
| seq 16k, batch 1 | 2,447.5 | 3,087.1 |

Limits: 1k batch 1 is slower than base (cause not found). Peak memory rises at every batch-1 point, to 126.9 of 141 GiB
at 16k. 32k does not fit on an H200 for either side. Not tested: B200, B300, more than one GPU, online GRPO.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1 --out /tmp/halo-measure
```

One H200, about 2 minutes per launch. Raw results: `competition/results/`.

## Third-party materials

Halo (whitecircle/halo) at base commit `70cd62be`, Muse Glimmer 30B (meta-models/Muse-Glimmer-30B), PyTorch, Triton,
peft. Nothing else reused.

## Platforms used

- **Modal**: all profiling and benchmark runs, on a single H200 (`competition/modal_profile.py`).
- Coding agent: Claude Code (Claude Sonnet 5.5).
