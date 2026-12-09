"""Muse Glimmer's norms on fused kernels: the centered norm on Triton, the others on torch's ``F.rms_norm``. Upstream's centered sandwich norm and its RMS norm compute in
fp32 through a chain of fp32 temporaries and round once; the fused kernel computes the same in one launch a direction.
``HALO_MUSE_GLIMMER_NATIVE_NORMS=0`` leaves upstream's forwards."""

import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer

from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

from halo.env import env_flag, env_int
from halo.kernels.gated_residual import grouped_rms_norm
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_CENTERED_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward


def _centered_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """``x · rsqrt(mean(x²) + eps) · (1 + w)`` in fp32, rounded once to ``x``'s dtype, in one Triton launch a direction
    with no fp32 copy of ``x`` or the weight (``grouped_rms_norm`` with one stream)."""
    return grouped_rms_norm(x.reshape(-1, x.shape[-1]), self.weight, self.eps, 1).view(x.shape)


def _norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Weightless (the q/k, embedding and perception norms): the fused kernel normalizes in fp32 and rounds once, on the
    input as it comes. With a scale, the weight multiplies in fp32 before the one rounding."""
    shape = (hidden_states.shape[-1],)
    if not self.with_scale:
        return F.rms_norm(hidden_states, shape, None, self.eps)
    return F.rms_norm(hidden_states.float(), shape, self.weight.float(), self.eps).type_as(hidden_states)


def _save_frozen_gemms(ctx, op, *args, **kwargs):
    """Policy for the checkpoint: a frozen weight's matrix multiply is saved, not recomputed. Everything else (the LoRA
    GEMMs, dropout, norms, elementwise) is recomputed as under full checkpointing."""
    if op is torch.ops.aten.mm.default and not args[1].requires_grad:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _selective_contexts():
    return create_selective_checkpoint_contexts(_save_frozen_gemms)


# Peak allocated of a fully checkpointed step beyond the memory held at layer 0 (the head loss dominates it), per token,
# fitted to the row's 4,096 and 16,384 token launches: 71.2 and 111.8 GiB over 58 GiB held at layer 0.
_STEP_BYTES_PER_TOKEN = 3.3 * 2**20
_DEVICE_FRACTION = 0.90
_save_from = [10**9]  # first layer index whose frozen GEMM outputs are saved; set at layer 0 of each forward


def _layers_to_save(layer, hidden: torch.Tensor) -> int:
    """``HALO_MUSE_GLIMMER_SAVE_LAYERS`` if set, else as many layers as keep the step's predicted peak under
    ``_DEVICE_FRACTION`` of the device: a layer holds ``tokens × Σ out_features`` of its frozen linears."""
    forced = env_int("HALO_MUSE_GLIMMER_SAVE_LAYERS", None)
    if forced is not None:
        return forced
    tokens = hidden.numel() // hidden.shape[-1]
    per_layer = tokens * hidden.element_size() * sum(
        m.out_features for m in layer.modules() if isinstance(m, torch.nn.Linear) and not m.weight.requires_grad
    )
    free = (
        _DEVICE_FRACTION * torch.cuda.get_device_properties(hidden.device).total_memory
        - torch.cuda.memory_allocated(hidden.device)
        - tokens * _STEP_BYTES_PER_TOKEN
    )
    return max(0, int(free // per_layer)) if per_layer else 0


def _checkpoint_func(self):
    """The layer's checkpoint function. The last layers that fit the memory keep their frozen GEMM outputs through the
    forward, so the backward's recompute skips those multiplies; backward reaches them first, so what they hold is freed
    first."""
    raw = self.__dict__.get("_gc_raw")
    if raw is None:
        return None

    def checkpoint(function, *args, **kwargs):
        index = self.self_attn.layer_idx
        if index == 0:
            _save_from[0] = self.config.num_hidden_layers - _layers_to_save(self, args[0])
        if index >= _save_from[0]:
            kwargs.setdefault("context_fn", _selective_contexts)
        return raw(function, *args, **kwargs)

    return checkpoint


def _set_checkpoint_func(self, func):
    self.__dict__["_gc_raw"] = func


_PATCHES = (
    (modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm, _centered_norm_forward, ("self", "x")),
    (modeling_muse_glimmer.MuseGlimmerRMSNorm, _norm_forward, ("self", "hidden_states")),
)


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    layer = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    if not isinstance(layer.__dict__.get("_gradient_checkpointing_func"), property):
        layer._gradient_checkpointing_func = property(_checkpoint_func, _set_checkpoint_func)
    if not env_flag("HALO_MUSE_GLIMMER_NATIVE_NORMS", True):
        return
    for owner, forward, parameters in _PATCHES:
        if owner.forward is forward:
            continue
        verify_upstream_parameters(owner.forward, parameters, forward.__name__)
        patch_layer_forward(owner, forward)
