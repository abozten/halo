"""Muse Glimmer's norms on fused kernels: the centered norm on Triton, the others on torch's ``F.rms_norm``. Upstream's centered sandwich norm and its RMS norm compute in
fp32 through a chain of fp32 temporaries and round once; the fused kernel computes the same in one launch a direction.
``HALO_MUSE_GLIMMER_NATIVE_NORMS=0`` leaves upstream's forwards."""

import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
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


_PATCHES = (
    (modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm, _centered_norm_forward, ("self", "x")),
    (modeling_muse_glimmer.MuseGlimmerRMSNorm, _norm_forward, ("self", "hidden_states")),
)


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    if not env_flag("HALO_MUSE_GLIMMER_NATIVE_NORMS", True):
        return
    for owner, forward, parameters in _PATCHES:
        if owner.forward is forward:
            continue
        verify_upstream_parameters(owner.forward, parameters, forward.__name__)
        patch_layer_forward(owner, forward)
