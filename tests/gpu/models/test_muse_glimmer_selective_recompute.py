#!/usr/bin/env python
"""Muse Glimmer's selective recompute: a non-reentrant checkpoint whose ``context_fn`` saves the frozen weights'
matrix multiplies gives bit-for-bit the outputs and gradients of full checkpointing (dropout mask included) and runs
exactly those multiplies once fewer; the layer's checkpoint function applies it, sizes the saving layers from memory
and leaves full checkpointing when ``HALO_MUSE_GLIMMER_SAVE_LAYERS=0``."""

import os
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import _layers_to_save, _selective_contexts, apply_muse_glimmer_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
TOKENS, HIDDEN, RANK = 512, 256, 8


class MmCount(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += func is torch.ops.aten.mm.default
        return func(*args, **(kwargs or {}))


def _run(function, x, params, **checkpoint_kwargs):
    """``(output, input grad, parameter grads, mm count)`` of one forward and backward under a seeded RNG."""
    torch.manual_seed(7)
    x = x.detach().clone().requires_grad_()
    for p in params:
        p.grad = None
    with MmCount() as counter:
        out = checkpoint(function, x, use_reentrant=False, **checkpoint_kwargs)
        out.float().square().sum().backward()
    return out.detach(), x.grad, [p.grad.clone() for p in params], counter.count


def _toy():
    generator = torch.Generator(device=DEV).manual_seed(0)
    frozen = [(torch.randn(HIDDEN * 2, HIDDEN, device=DEV, generator=generator) * 0.05).bfloat16() for _ in range(2)]
    a = (torch.randn(RANK, HIDDEN, device=DEV, generator=generator) * 0.05).bfloat16().requires_grad_()
    b = (torch.randn(HIDDEN * 2, RANK, device=DEV, generator=generator) * 0.05).bfloat16().requires_grad_()
    x = torch.randn(TOKENS, HIDDEN, device=DEV, generator=generator).bfloat16()

    def function(x):
        gate, up = F.linear(x, frozen[0]), F.linear(x, frozen[1])
        lora = F.linear(F.linear(F.dropout(x, 0.1), a), b)
        return F.silu(gate + 2 * lora) * up

    return function, x, [a, b]


def check_same_results_one_matmul_fewer_each() -> None:
    function, x, params = _toy()
    full = _run(function, x, params)
    selective = _run(function, x, params, context_fn=_selective_contexts)
    assert torch.equal(full[0], selective[0]), "the output differs"
    assert torch.equal(full[1], selective[1]), "the input gradient differs"
    for name, f, s in zip("AB", full[2], selective[2], strict=True):
        assert torch.equal(f, s), f"LoRA {name}'s gradient differs"
    # Two frozen multiplies, recomputed once under full checkpointing and not under the selective one.
    assert full[3] - selective[3] == 2, f"{full[3]} multiplies under full checkpointing, {selective[3]} under selective"
    log(f"  results equal bit for bit; multiplies {full[3]} -> {selective[3]}")


def _layer() -> MuseGlimmerTextDecoderLayer:
    config = MuseGlimmerTextConfig(
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["full_attention"] * 4,
    )
    layer = MuseGlimmerTextDecoderLayer(config, 0).to(DEV, torch.bfloat16)
    layer.requires_grad_(False)
    layer.mlp.down_proj.weight.requires_grad_(True)  # a trained one is not saved
    return layer


def _layer_mm_count(layer, hidden) -> int:
    layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    x = hidden.detach().clone().requires_grad_()
    with MmCount() as counter:
        out = layer._gradient_checkpointing_func(layer.mlp, x)
        out.float().square().sum().backward()
    return counter.count


def check_layer_hook() -> None:
    apply_muse_glimmer_patches()
    layer = _layer()
    hidden = torch.randn(1, TOKENS, HIDDEN, device=DEV).bfloat16()
    layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    assert layer._gradient_checkpointing_func is not layer.__dict__["_gc_raw"], "the layer's function is not wrapped"

    os.environ["HALO_MUSE_GLIMMER_SAVE_LAYERS"] = "0"
    off = _layer_mm_count(layer, hidden)
    os.environ["HALO_MUSE_GLIMMER_SAVE_LAYERS"] = "4"
    on = _layer_mm_count(layer, hidden)
    del os.environ["HALO_MUSE_GLIMMER_SAVE_LAYERS"]
    # The MLP's gate and up are frozen and saved; its down projection trains, so that multiply is recomputed.
    assert off - on == 2, f"{off} multiplies with saving off, {on} with it on"
    assert muse_glimmer._save_from[0] == 0, "layer 0 was not marked to save with 4 layers forced"
    log(f"  hook: multiplies {off} -> {on}")


def check_auto_count_follows_the_budget() -> None:
    layer = _layer()
    frozen_out_features = 2048  # q 256, k 128, v 128, o 256, attention gate 256, MLP gate 512 and up 512
    free = muse_glimmer._DEVICE_FRACTION * torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()
    muse_glimmer._STEP_BYTES_PER_TOKEN, step_bytes = 0, muse_glimmer._STEP_BYTES_PER_TOKEN
    try:
        # Headroom for 5.5 layers' saved outputs, then for none.
        tokens = int(free / (5.5 * frozen_out_features * 2))
        count = _layers_to_save(layer, torch.empty(tokens, 1, device=DEV, dtype=torch.bfloat16))
        assert count == 5, f"headroom for 5.5 layers gave {count}"
        none = _layers_to_save(layer, torch.empty(1000 * tokens, 1, device=DEV, dtype=torch.bfloat16))
        assert none == 0, f"no headroom gave {none}"
    finally:
        muse_glimmer._STEP_BYTES_PER_TOKEN = step_bytes
    log("  auto count: 5 for headroom of 5.5 layers, 0 for none")


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_selective_recompute", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "same_results_one_matmul_fewer_each", check_same_results_one_matmul_fewer_each)
    record_check(checks, "layer_hook", check_layer_hook)
    record_check(checks, "auto_count_follows_the_budget", check_auto_count_follows_the_budget)
    return {"checks": checks}


if __name__ == "__main__":
    run()
