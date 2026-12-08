#!/usr/bin/env python
"""Muse Glimmer's norm patches reach its two norm classes at load and no other family's, the knob leaves upstream's
forwards, a second install changes nothing, and each replacement computes upstream's norm in fp32, gradients included.
Bit-for-bit agreement in bf16 is the GPU suite's (``tests/gpu/models/test_muse_glimmer_norms.py``)."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import (
    UPSTREAM_CENTERED_NORM_FORWARD,
    UPSTREAM_NORM_FORWARD,
    _centered_norm_forward,
    _norm_forward,
    apply_muse_glimmer_patches,
)

_CLASSES = {
    modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm: (UPSTREAM_CENTERED_NORM_FORWARD, _centered_norm_forward),
    modeling_muse_glimmer.MuseGlimmerRMSNorm: (UPSTREAM_NORM_FORWARD, _norm_forward),
}


@pytest.fixture(autouse=True)
def upstream_forwards(monkeypatch):
    """Each test starts from upstream's forwards, whatever an earlier one in this process installed."""
    monkeypatch.delenv("HALO_MUSE_GLIMMER_NATIVE_NORMS", raising=False)
    for owner, (upstream, _) in _CLASSES.items():
        monkeypatch.setattr(owner, "forward", upstream)


def _forwards() -> list:
    return [owner.forward for owner in _CLASSES]


@pytest.mark.parametrize(
    ("model_type", "patched"), [("muse_glimmer", True), ("muse_glimmer_text", True), ("qwen3", False)]
)
def test_load_patches_muse_glimmer_alone(model_type, patched):
    apply_family_patches(SimpleNamespace(model_type=model_type), None)
    expected = [toolkit if patched else upstream for upstream, toolkit in _CLASSES.values()]
    assert _forwards() == expected


def test_knob_off_leaves_upstream(monkeypatch):
    monkeypatch.setenv("HALO_MUSE_GLIMMER_NATIVE_NORMS", "0")
    apply_muse_glimmer_patches()
    assert _forwards() == [upstream for upstream, _ in _CLASSES.values()]


def test_second_install_changes_nothing():
    apply_muse_glimmer_patches()
    first = _forwards()
    apply_muse_glimmer_patches()
    assert _forwards() == first == [toolkit for _, toolkit in _CLASSES.values()]


def test_upstream_signature_change_fails_loud(monkeypatch):
    monkeypatch.setattr(modeling_muse_glimmer.MuseGlimmerRMSNorm, "forward", lambda self, x, scale: x)
    with pytest.raises(RuntimeError, match="re-derive it"):
        muse_glimmer.apply_muse_glimmer_patches()


def _grads(forward, module, x, probe):
    x = x.detach().requires_grad_()
    weight = getattr(module, "weight", None)
    if weight is not None:
        weight.grad = None
    out = forward(module, x)
    out.backward(probe)
    return out.detach(), x.grad, None if weight is None else weight.grad.clone()


@pytest.mark.parametrize(
    "build",
    [
        lambda: modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(64, eps=1e-5),
        lambda: modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=1e-6, with_scale=False),
        lambda: modeling_muse_glimmer.MuseGlimmerRMSNorm(64, eps=1e-6, with_scale=True),
    ],
    ids=["centered", "weightless", "scaled"],
)
def test_replacement_computes_upstreams_norm(build):
    torch.manual_seed(0)
    module = build()
    if getattr(module, "weight", None) is not None:
        with torch.no_grad():
            module.weight.normal_(0.5, 0.3)
    x, probe = torch.randn(3, 5, 64) * 3, torch.randn(3, 5, 64)
    upstream, toolkit = _CLASSES[type(module)]
    for a, b in zip(_grads(toolkit, module, x, probe), _grads(upstream, module, x, probe), strict=True):
        if a is None or b is None:
            assert a is b
        else:
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
