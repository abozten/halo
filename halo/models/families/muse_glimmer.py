"""Muse Glimmer's norms on fused kernels: the centered norm on Triton, the others on torch's ``F.rms_norm``. Upstream's centered sandwich norm and its RMS norm compute in
fp32 through a chain of fp32 temporaries and round once; the fused kernel computes the same in one launch a direction.
``HALO_MUSE_GLIMMER_NATIVE_NORMS=0`` leaves upstream's forwards."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag, env_int
from halo.kernels.gated_residual import grouped_rms_norm
from halo.kernels.qk_norm_rope import qk_norm_rope
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_CENTERED_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_ATTENTION_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward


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
    per_layer = (
        tokens
        * hidden.element_size()
        * sum(m.out_features for m in layer.modules() if isinstance(m, torch.nn.Linear) and not m.weight.requires_grad)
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


def _attention_forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
    """Upstream's attention with the q/k norm, q scale and RoPE in one kernel each for q and k. NoPE layers, a cache and
    a rotary width other than ``head_dim`` take upstream's forward."""
    if (
        hidden_states.dtype is not torch.bfloat16
        or position_embeddings is None
        or cache is not None
        or position_embeddings[0].shape[-1] != self.head_dim
    ):
        return UPSTREAM_ATTENTION_FORWARD(self, hidden_states, position_embeddings, attention_mask, cache, **kwargs)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings
    eps = self.qk_norm.eps
    query_states = qk_norm_rope(self.q_proj(hidden_states).view(hidden_shape), cos, sin, self.qk_scale_factor, eps)
    key_states = qk_norm_rope(self.k_proj(hidden_states).view(hidden_shape), cos, sin, 1.0, eps)
    query_states, key_states = query_states.transpose(1, 2), key_states.transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(self.gate_proj(hidden_states))
    return self.o_proj(attn_output), attn_weights


_PATCHES = (
    (modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm, _centered_norm_forward, ("self", "x")),
    (modeling_muse_glimmer.MuseGlimmerRMSNorm, _norm_forward, ("self", "hidden_states")),
)


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    layer = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    if not isinstance(layer.__dict__.get("_gradient_checkpointing_func"), property):
        layer._gradient_checkpointing_func = property(_checkpoint_func, _set_checkpoint_func)
    attention = modeling_muse_glimmer.MuseGlimmerTextAttention
    if (
        env_flag("HALO_MUSE_GLIMMER_FUSED_QK", True)
        and getattr(attention.forward, "__wrapped__", None) is not _attention_forward
    ):
        verify_upstream_parameters(
            attention.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
            "_attention_forward",
        )
        attention.forward = takes_legacy_cache_names(_attention_forward)
    if not env_flag("HALO_MUSE_GLIMMER_NATIVE_NORMS", True):
        return
    for owner, forward, parameters in _PATCHES:
        if owner.forward is forward:
            continue
        verify_upstream_parameters(owner.forward, parameters, forward.__name__)
        patch_layer_forward(owner, forward)
