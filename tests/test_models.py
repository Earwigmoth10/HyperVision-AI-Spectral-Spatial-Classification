"""Shapes, attention behaviour and loss."""
import numpy as np
import pytest
import torch

from src.losses.classification_loss import build_loss, class_weights
from src.models import build_model
from src.models.attention_modules import SpatialAttention, SpectralAttention
from src.models.fusion_module import FusionModule

NAMES = ["spectral", "spatial", "fusion", "attention", "attention_spectral", "attention_spatial"]


@pytest.mark.parametrize("name", NAMES)
def test_output_shape_and_gradients(name):
    model = build_model(name, 5, 1, {})
    out = model(torch.randn(4, 30, 7, 7), torch.randn(4, 1, 7, 7))
    assert out.shape == (4, 5)
    out.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_branches_ignore_the_other_input():
    a, b = torch.randn(2, 30, 7, 7), torch.randn(2, 1, 7, 7)
    spectral = build_model("spectral", 3, 1, {}).eval()
    spatial = build_model("spatial", 3, 1, {}).eval()
    other = a.clone()
    other[:, :, 0, 0] += 10  # a neighbour, not the centre
    assert torch.equal(spectral(a, b), spectral(other, b + 1))
    assert torch.equal(spatial(a, b), spatial(a + 1, b))


@pytest.mark.parametrize("module,shape", [(SpectralAttention(), (2, 8, 20)),
                                          (SpatialAttention(), (2, 8, 5, 5))])
def test_attention_really_reweights(module, shape):
    x = torch.randn(*shape)
    y = module(x)
    w = module.last_weights
    assert w.shape[1] == 1 and ((w > 0) & (w < 1)).all()
    assert torch.allclose(y, x * w) and not torch.allclose(x, y)


def test_attention_is_used_in_forward():
    model = build_model("attention", 3, 1, {}).eval()
    model(torch.randn(2, 30, 7, 7), torch.randn(2, 1, 7, 7))
    assert model.spectral.attention.last_weights is not None
    assert model.spatial.attention.last_weights is not None


@pytest.mark.parametrize("mode", ["concat", "gated"])
def test_fusion_output(mode):
    assert FusionModule(16, mode)(torch.randn(3, 16), torch.randn(3, 16)).shape == (3, 16)


def test_losses():
    labels = np.array([0] * 90 + [1] * 10)
    w = class_weights(labels, 3)
    assert w[1] > w[0] and w[2] == 0
    logits, y = torch.zeros(4, 3), torch.tensor([0, 1, 2, 0])
    for name in ("cross_entropy", "weighted", "label_smoothing"):
        assert build_loss(name, labels, 3)(logits, y).item() == pytest.approx(np.log(3), rel=1e-5)
    with pytest.raises(ValueError):
        build_loss("focal", labels, 3)
