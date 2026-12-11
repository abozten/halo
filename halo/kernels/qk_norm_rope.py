"""Muse Glimmer's q/k path, ``rotary(rms_norm(x) * scale)``, in one launch a direction over ``[B, S, H, D]`` rows.

The forward keeps upstream's bf16 roundings (norm, scale, each RoPE product and their sum), so it differs only in the
norm's fp32 summation order. The backward is the exact fp32 gradient, rounded once. One program per row, no atomics."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _round_bf16(x):
    # Opaque to the compiler, which otherwise fuses a rounded product into the next add and skips the rounding.
    return tl.inline_asm_elementwise(
        "{.reg .b16 t; cvt.rn.bf16.f32 t, $1; cvt.f32.bf16 $0, t;}",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _fwd_kernel(x_ptr, cos_ptr, sin_ptr, out_ptr, rstd_ptr, heads, table_rows, scale, eps, HALF: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    pos = (row // heads) % table_rows  # b * S + s into cos and sin's [B or 1, S, D] rows
    cols = tl.arange(0, HALF)
    x1 = tl.load(x_ptr + row * 2 * HALF + cols).to(tl.float32)
    x2 = tl.load(x_ptr + row * 2 * HALF + HALF + cols).to(tl.float32)
    rstd = tl.rsqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / (2 * HALF) + eps)
    tl.store(rstd_ptr + row, rstd)
    # Round after the norm and after the scale, as upstream's two bf16 ops do.
    n1 = _round_bf16(x1 * rstd)
    n2 = _round_bf16(x2 * rstd)
    n1 = _round_bf16(n1 * scale)
    n2 = _round_bf16(n2 * scale)
    c1 = tl.load(cos_ptr + pos * 2 * HALF + cols).to(tl.float32)
    c2 = tl.load(cos_ptr + pos * 2 * HALF + HALF + cols).to(tl.float32)
    s1 = tl.load(sin_ptr + pos * 2 * HALF + cols).to(tl.float32)
    s2 = tl.load(sin_ptr + pos * 2 * HALF + HALF + cols).to(tl.float32)
    # rotate_half(n) = (-n2, n1); each product, then the sum, rounds to bf16.
    a1 = _round_bf16(n1 * c1)
    b1 = _round_bf16(-n2 * s1)
    a2 = _round_bf16(n2 * c2)
    b2 = _round_bf16(n1 * s2)
    tl.store(out_ptr + row * 2 * HALF + cols, _round_bf16(a1 + b1).to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + row * 2 * HALF + HALF + cols, _round_bf16(a2 + b2).to(out_ptr.dtype.element_ty))


@triton.jit
def _bwd_kernel(g_ptr, x_ptr, cos_ptr, sin_ptr, rstd_ptr, dx_ptr, heads, table_rows, scale, HALF: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    pos = (row // heads) % table_rows
    cols = tl.arange(0, HALF)
    base = row * 2 * HALF
    g1 = tl.load(g_ptr + base + cols).to(tl.float32)
    g2 = tl.load(g_ptr + base + HALF + cols).to(tl.float32)
    c1 = tl.load(cos_ptr + pos * 2 * HALF + cols).to(tl.float32)
    c2 = tl.load(cos_ptr + pos * 2 * HALF + HALF + cols).to(tl.float32)
    s1 = tl.load(sin_ptr + pos * 2 * HALF + cols).to(tl.float32)
    s2 = tl.load(sin_ptr + pos * 2 * HALF + HALF + cols).to(tl.float32)
    # out1 = n1 c1 - n2 s1, out2 = n2 c2 + n1 s2: the transpose of that rotation, then the scale.
    dy1 = (g1 * c1 + g2 * s2) * scale
    dy2 = (g2 * c2 - g1 * s1) * scale
    x1 = tl.load(x_ptr + base + cols).to(tl.float32)
    x2 = tl.load(x_ptr + base + HALF + cols).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    mean_dot = (tl.sum(dy1 * x1, axis=0) + tl.sum(dy2 * x2, axis=0)) / (2 * HALF)
    corr = rstd * rstd * mean_dot
    tl.store(dx_ptr + base + cols, (rstd * (dy1 - x1 * corr)).to(dx_ptr.dtype.element_ty))
    tl.store(dx_ptr + base + HALF + cols, (rstd * (dy2 - x2 * corr)).to(dx_ptr.dtype.element_ty))


class _QkNormRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, scale, eps):
        batch, seq, heads, dim = x.shape
        out = torch.empty_like(x)
        rstd = torch.empty(batch * seq * heads, device=x.device, dtype=torch.float32)
        _fwd_kernel[(batch * seq * heads,)](
            x, cos, sin, out, rstd, heads, cos.shape[0] * seq, scale, eps, HALF=dim // 2
        )
        ctx.save_for_backward(x, cos, sin, rstd)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad):
        x, cos, sin, rstd = ctx.saved_tensors
        batch, seq, heads, dim = x.shape
        grad = grad.contiguous()
        dx = torch.empty_like(x)
        _bwd_kernel[(batch * seq * heads,)](
            grad, x, cos, sin, rstd, dx, heads, cos.shape[0] * seq, ctx.scale, HALF=dim // 2
        )
        return dx, None, None, None, None


def qk_norm_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, scale: float, eps: float) -> torch.Tensor:
    """bf16 only: the kernel's roundings are bf16's. ``x`` is contiguous ``[B, S, H, D]``; ``cos`` and ``sin`` are contiguous ``[B, S, D]`` or ``[1, S, D]`` shared across the batch, in ``x``'s dtype."""
    if cos.shape[0] not in (1, x.shape[0]) or cos.shape[1] != x.shape[1] or sin.shape != cos.shape:
        raise ValueError(f"cos {tuple(cos.shape)} and sin {tuple(sin.shape)} do not fit x {tuple(x.shape)}")
    if x.dtype is not torch.bfloat16:
        raise ValueError(f"qk_norm_rope rounds to bfloat16, not {x.dtype}")
    return _QkNormRope.apply(x.contiguous(), cos.contiguous(), sin.contiguous(), float(scale), float(eps))
