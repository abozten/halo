#!/usr/bin/env python
"""Muse Glimmer's q/k norm, scale and RoPE in one kernel at the release's shape (32 heads, head_dim 128, bf16): the
output matches upstream's three-step path in all but a few elements, both gradients sit as close to an fp64 path as
upstream's, and the kernel takes less time forward and backward."""

import time

import torch
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerRMSNorm, apply_rotary_pos_emb

from halo.kernels.qk_norm_rope import qk_norm_rope
from halo.models.families.muse_glimmer import UPSTREAM_NORM_FORWARD
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEV = "cuda"
HEADS, HEAD_DIM, TOKENS, EPS, Q_SCALE = 32, 128, 4096, 1e-6, 3.87
REPEATS = 20
# Only the norm's fp32 sum order differs, so an element at a rounding midpoint can land one bf16 step away.
DIFFERING_FRACTION_MAX = 1e-3
ERROR_RATIO_MAX = 1.05


NORM = MuseGlimmerRMSNorm(eps=EPS, with_scale=False)


def _upstream(x, cos, sin, scale):
    # x is [B, S, H, D]; upstream normalizes the transposed view, scales, then rotates.
    n = UPSTREAM_NORM_FORWARD(NORM, x.transpose(1, 2)) * scale
    return apply_rotary_pos_emb(n, n, cos, sin)[0]


def _reference(x, cos, sin, scale):
    x = x.double().transpose(1, 2)
    n = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * scale
    half = n.shape[-1] // 2
    rotated = torch.cat((-n[..., half:], n[..., :half]), dim=-1)
    return n * cos.double().unsqueeze(1) + rotated * sin.double().unsqueeze(1)


def _run(fn, x, cos, sin, scale, probe):
    x.grad = None
    out = fn(x, cos, sin, scale)
    out.backward(probe)
    return out.detach(), x.grad.clone()


def _seconds(fn, *args) -> float:
    _run(fn, *args)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(REPEATS):
        _run(fn, *args)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / REPEATS


def _kernel(x, cos, sin, scale):
    return qk_norm_rope(x, cos, sin, scale, EPS).transpose(1, 2)


def check_matches_upstream(scale: float) -> None:
    generator = torch.Generator(device=DEV).manual_seed(int(scale))
    x = (torch.randn(1, TOKENS, HEADS, HEAD_DIM, device=DEV, generator=generator) * 2).bfloat16().requires_grad_()
    angles = torch.rand(1, TOKENS, HEAD_DIM // 2, device=DEV, generator=generator) * 100
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    probe = torch.randn(1, HEADS, TOKENS, HEAD_DIM, device=DEV, generator=generator).bfloat16()
    args = (x, cos, sin, scale, probe)
    up_out, up_grad = _run(_upstream, *args)
    k_out, k_grad = _run(_kernel, *args)
    x64 = x.detach().double().requires_grad_()
    ref = _reference(x64, cos, sin, scale)
    ref.backward(probe.double())
    differing = (k_out != up_out).float().mean().item()
    log(
        f"  scale {scale}: differs from upstream in {differing:.2e}, max abs {(k_out.float() - up_out.float()).abs().max().item():.3e}"
    )
    for name, a, b, r in (("output", k_out, up_out, ref.detach()), ("grad", k_grad, up_grad, x64.grad)):
        ka, ua = fro_rel_err(a, r), fro_rel_err(b, r)
        log(f"  scale {scale}: {name} error {ka:.3e} vs upstream {ua:.3e}")
        assert ka <= ERROR_RATIO_MAX * ua, f"scale {scale}: {name} sits {ka:.3e} from fp64 against upstream's {ua:.3e}"
    assert differing <= DIFFERING_FRACTION_MAX, f"scale {scale}: output differs from upstream in {differing:.2e}"
    up_s, k_s = _seconds(_upstream, *args), _seconds(_kernel, *args)
    log(f"  scale {scale}: upstream {up_s * 1e3:.3f} ms, kernel {k_s * 1e3:.3f} ms forward+backward")
    assert k_s < up_s, f"scale {scale}: kernel {k_s * 1e3:.3f} ms against upstream's {up_s * 1e3:.3f} ms"


def check_shared_table_batch() -> None:
    """A batch of 16 rows reads the one [1, S, D] table every layer shares, exactly as it reads the same table
    expanded to [16, S, D]: an index past the table's end would fault or differ."""
    batch, seq = 16, 1024
    generator = torch.Generator(device=DEV).manual_seed(7)
    x = (torch.randn(batch, seq, HEADS, HEAD_DIM, device=DEV, generator=generator) * 2).bfloat16().requires_grad_()
    angles = torch.rand(1, seq, HEAD_DIM // 2, device=DEV, generator=generator) * 100
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    probe = torch.randn(batch, HEADS, seq, HEAD_DIM, device=DEV, generator=generator).bfloat16()
    shared_out, shared_grad = _run(_kernel, x, cos, sin, Q_SCALE, probe)
    full_out, full_grad = _run(_kernel, x, cos.expand(batch, -1, -1), sin.expand(batch, -1, -1), Q_SCALE, probe)
    torch.cuda.synchronize()
    assert torch.equal(shared_out, full_out), "a shared table changed the output"
    assert torch.equal(shared_grad, full_grad), "a shared table changed the gradient"
    up_out, _ = _run(_upstream, x, cos, sin, Q_SCALE, probe)
    differing = (shared_out != up_out).float().mean().item()
    assert differing <= DIFFERING_FRACTION_MAX, f"batch {batch}: output differs from upstream in {differing:.2e}"


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_qk_norm_rope", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "q_scaled", lambda: check_matches_upstream(Q_SCALE))
    record_check(checks, "k_unscaled", lambda: check_matches_upstream(1.0))
    record_check(checks, "shared_table_batch", check_shared_table_batch)
    return {"checks": checks}


if __name__ == "__main__":
    run()
