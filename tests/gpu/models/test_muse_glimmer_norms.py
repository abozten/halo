#!/usr/bin/env python
"""Muse Glimmer's norms on torch's fused ``F.rms_norm`` at the release's width (6656, head_dim 128) in bf16, on the
centered sandwich norm with its weight frozen and trained, the weightless q norm on the attention's transposed view and
the scaled final norm: the output and every gradient are as close to an fp64 norm as upstream's, differ from upstream's
in a few elements by one rounding, and take less time forward and backward."""

import time

import torch
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerRMSNorm, MuseGlimmerTextCenteredRMSNorm

from halo.models.families.muse_glimmer import (
    UPSTREAM_CENTERED_NORM_FORWARD,
    UPSTREAM_NORM_FORWARD,
    _centered_norm_forward,
    _norm_forward,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, HEADS, HEAD_DIM, TOKENS = 6656, 32, 128, 4096
# The release's rms_norm_eps and post_norm_eps sit on separate norms of one layer.
EPSILONS = (1e-6, 1e-5)
REPEATS = 20
# Both sides compute in fp32 and round once to bf16; their fp32 sums differ in order, so an element whose fp32 value sits
# at a rounding midpoint lands on the neighbouring bf16 value. About 4 in a million did on an H200.
DIFFERING_FRACTION_MAX = 1e-4
ERROR_RATIO_MAX = 1.01


def _run(forward, module, x, probe):
    """``(output, input gradient, weight gradient or None)`` of one forward and backward."""
    x.grad = None
    weight = getattr(module, "weight", None)
    if weight is not None:
        weight.grad = None
    out = forward(module, x)
    out.backward(probe)
    return out.detach(), x.grad.clone(), None if weight is None or weight.grad is None else weight.grad.clone()


def _seconds(forward, module, x, probe) -> float:
    _run(forward, module, x, probe)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(REPEATS):
        _run(forward, module, x, probe)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / REPEATS


def _fp64_reference(module, x, probe):
    """Upstream's arithmetic in fp64 on the same bf16 inputs and parameters."""
    x64 = x.detach().double().requires_grad_()
    weight = getattr(module, "weight", None)
    w64 = None if weight is None else weight.detach().double().requires_grad_(weight.requires_grad)
    normed = x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + module.eps)
    if isinstance(module, MuseGlimmerTextCenteredRMSNorm):
        out = normed * (1.0 + w64)
    else:
        out = normed if w64 is None else normed * w64
    out.backward(probe.double())
    return out.detach(), x64.grad, None if w64 is None or w64.grad is None else w64.grad


def _check_matches_upstream(label: str, upstream_forward, toolkit_forward, module, x, probe) -> None:
    upstream = _run(upstream_forward, module, x, probe)
    toolkit = _run(toolkit_forward, module, x, probe)
    reference = _fp64_reference(module, x, probe)
    for name, a, b, ref in zip(("output", "input grad", "weight grad"), toolkit, upstream, reference, strict=True):
        assert (a is None) == (b is None) == (ref is None), f"{label}: {name} present on one side only"
        if a is None:
            continue
        differing = (a != b).float().mean().item()
        # The weight's gradient sums over every token, so the two orders flip more of its roundings: held by error alone.
        if name != "weight grad":
            assert differing <= DIFFERING_FRACTION_MAX, (
                f"{label}: {name} differs from upstream in {differing:.2e} of it"
            )
        toolkit_err, upstream_err = fro_rel_err(a, ref), fro_rel_err(b, ref)
        assert toolkit_err <= ERROR_RATIO_MAX * upstream_err, (
            f"{label}: {name} sits {toolkit_err:.3e} from fp64 against upstream's {upstream_err:.3e}"
        )
        log(f"  {label}: {name} differs in {differing:.1e}, error {toolkit_err:.3e} vs upstream {upstream_err:.3e}")
    up_s, tk_s = _seconds(upstream_forward, module, x, probe), _seconds(toolkit_forward, module, x, probe)
    log(f"  {label}: upstream {up_s * 1e3:.3f} ms, toolkit {tk_s * 1e3:.3f} ms forward+backward")
    assert tk_s < up_s, f"{label}: the toolkit norm takes {tk_s * 1e3:.3f} ms against upstream's {up_s * 1e3:.3f} ms"


def check_centered_norm(trained_weight: bool) -> None:
    generator = torch.Generator(device=DEV).manual_seed(int(trained_weight))
    for eps in EPSILONS:
        norm = MuseGlimmerTextCenteredRMSNorm(HIDDEN, eps=eps).to(DEV, torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(torch.randn(HIDDEN, device=DEV, generator=generator) * 0.2)
        norm.weight.requires_grad_(trained_weight)
        x = (torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator) * 3).bfloat16().requires_grad_()
        probe = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).bfloat16()
        label = f"centered norm, eps {eps}, weight {'trained' if trained_weight else 'frozen'}"
        _check_matches_upstream(label, UPSTREAM_CENTERED_NORM_FORWARD, _centered_norm_forward, norm, x, probe)


def check_qk_norm() -> None:
    generator = torch.Generator(device=DEV).manual_seed(2)
    norm = MuseGlimmerRMSNorm(eps=1e-6, with_scale=False).to(DEV)
    # The attention normalizes q as view(...).transpose(1, 2): a non-contiguous [1, heads, T, head_dim].
    q = (torch.randn(1, TOKENS, HEADS, HEAD_DIM, device=DEV, generator=generator) * 2).bfloat16().transpose(1, 2)
    q = q.detach().requires_grad_()
    probe = torch.randn(1, HEADS, TOKENS, HEAD_DIM, device=DEV, generator=generator).bfloat16()
    _check_matches_upstream("q norm", UPSTREAM_NORM_FORWARD, _norm_forward, norm, q, probe)


def check_scaled_norm() -> None:
    generator = torch.Generator(device=DEV).manual_seed(3)
    norm = MuseGlimmerRMSNorm(HIDDEN, eps=1e-6, with_scale=True).to(DEV, torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(1 + torch.randn(HIDDEN, device=DEV, generator=generator) * 0.2)
    x = (torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator) * 3).bfloat16().requires_grad_()
    probe = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).bfloat16()
    _check_matches_upstream("final norm", UPSTREAM_NORM_FORWARD, _norm_forward, norm, x, probe)


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_norms", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "centered_norm_frozen_weight", lambda: check_centered_norm(False))
    record_check(checks, "centered_norm_trained_weight", lambda: check_centered_norm(True))
    record_check(checks, "qk_norm", check_qk_norm)
    record_check(checks, "scaled_norm", check_scaled_norm)
    return {"checks": checks}


if __name__ == "__main__":
    run()
