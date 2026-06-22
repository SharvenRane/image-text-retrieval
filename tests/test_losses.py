"""Behavior tests for the symmetric InfoNCE contrastive loss."""

import math

import torch

from src.losses import (
    clip_contrastive_loss,
    info_nce_loss,
    similarity_matrix,
)


def test_loss_lower_for_matched_than_shuffled():
    """Matched pairs should give a lower loss than randomly shuffled pairs."""
    from src.data import make_synthetic_pairs

    img, txt = make_synthetic_pairs(n=64, dim=32, noise=0.05, seed=1)

    matched = clip_contrastive_loss(img, txt, logit_scale=10.0).item()

    # Break the correspondence by permuting the texts.
    perm = torch.randperm(img.shape[0], generator=torch.Generator().manual_seed(7))
    shuffled = clip_contrastive_loss(img, txt[perm], logit_scale=10.0).item()

    assert matched < shuffled


def test_perfectly_aligned_pairs_have_low_loss():
    """When image equals text exactly the loss approaches the optimum."""
    torch.manual_seed(0)
    emb = torch.randn(16, 32)
    loss = clip_contrastive_loss(emb, emb.clone(), logit_scale=20.0).item()
    # With identical, well separated embeddings the loss is near zero.
    assert loss < 0.01


def test_loss_is_non_negative_scalar():
    img, txt = torch.randn(8, 16), torch.randn(8, 16)
    loss = clip_contrastive_loss(img, txt)
    assert loss.dim() == 0
    assert loss.item() >= 0.0


def test_symmetric_loss_equals_average_of_two_directions():
    """The CLIP loss must equal the mean of the two one directional losses."""
    torch.manual_seed(3)
    img, txt = torch.randn(12, 24), torch.randn(12, 24)
    sym = clip_contrastive_loss(img, txt, logit_scale=5.0).item()
    i2t = info_nce_loss(img, txt, logit_scale=5.0).item()
    t2i = info_nce_loss(txt, img, logit_scale=5.0).item()
    assert math.isclose(sym, 0.5 * (i2t + t2i), rel_tol=1e-5, abs_tol=1e-6)


def test_random_batch_loss_near_log_n():
    """For random unrelated embeddings the loss sits around log(N)."""
    torch.manual_seed(5)
    n = 128
    img, txt = torch.randn(n, 64), torch.randn(n, 64)
    # Low temperature so similarities stay small and the loss approaches log(N).
    loss = clip_contrastive_loss(img, txt, logit_scale=1.0).item()
    assert abs(loss - math.log(n)) < 0.5


def test_similarity_matrix_shape_and_diagonal_dominance():
    """Aligned pairs should dominate their own row and column."""
    from src.data import make_synthetic_pairs

    img, txt = make_synthetic_pairs(n=20, dim=16, noise=0.02, seed=2)
    sim = similarity_matrix(img, txt, logit_scale=1.0)
    assert sim.shape == (20, 20)
    diag = sim.diagonal()
    off_max = (sim - torch.diag(diag)).max(dim=1).values
    assert torch.all(diag > off_max)


def test_loss_requires_matching_shapes():
    img, txt = torch.randn(8, 16), torch.randn(8, 32)
    try:
        clip_contrastive_loss(img, txt)
    except ValueError:
        return
    raise AssertionError("expected ValueError on shape mismatch")


def test_loss_is_differentiable():
    img = torch.randn(8, 16, requires_grad=True)
    txt = torch.randn(8, 16, requires_grad=True)
    loss = clip_contrastive_loss(img, txt, logit_scale=4.0)
    loss.backward()
    assert img.grad is not None and txt.grad is not None
    assert torch.isfinite(img.grad).all()
