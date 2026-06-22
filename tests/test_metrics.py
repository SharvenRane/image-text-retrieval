"""Behavior tests for recall at k retrieval metrics."""

import torch

from src.data import make_synthetic_pairs
from src.metrics import recall_at_k, retrieval_metrics


def test_recall_at_1_perfect_when_identity_scores():
    """Identity score matrix means every query's match is rank 1."""
    scores = torch.eye(10)
    assert recall_at_k(scores, 1) == 1.0


def test_recall_at_1_high_for_well_aligned_pairs():
    """Clearly aligned synthetic pairs give high recall at 1."""
    img, txt = make_synthetic_pairs(n=100, dim=64, noise=0.05, seed=11)
    metrics = retrieval_metrics(img, txt, ks=(1,))
    assert metrics["mean_recall@1"] > 0.95


def test_recall_at_1_low_when_pairs_are_unrelated():
    """Random unrelated embeddings give recall near chance, far below 1."""
    torch.manual_seed(4)
    n = 200
    img, txt = torch.randn(n, 32), torch.randn(n, 32)
    metrics = retrieval_metrics(img, txt, ks=(1,))
    # Chance level is 1/n. Allow generous slack but it must stay tiny.
    assert metrics["mean_recall@1"] < 0.1


def test_recall_is_monotone_in_k():
    """Recall at k cannot decrease as k grows."""
    img, txt = make_synthetic_pairs(n=80, dim=32, noise=0.4, seed=9)
    m = retrieval_metrics(img, txt, ks=(1, 5, 10))
    assert m["mean_recall@1"] <= m["mean_recall@5"] <= m["mean_recall@10"]


def test_recall_at_n_is_one():
    """With k equal to the batch size every query is trivially a hit."""
    img, txt = make_synthetic_pairs(n=30, dim=16, noise=2.0, seed=6)
    from src.losses import similarity_matrix

    scores = similarity_matrix(img, txt)
    assert recall_at_k(scores, 30) == 1.0


def test_recall_handles_ties_without_overcounting():
    """A row of all equal scores still counts at most as one hit per query."""
    scores = torch.zeros(5, 5)
    # Every candidate ties. The true match is within the top k for any k >= 1
    # because nothing scores strictly higher.
    assert recall_at_k(scores, 1) == 1.0


def test_retrieval_metrics_keys_present():
    img, txt = make_synthetic_pairs(n=16, dim=16, noise=0.1, seed=0)
    m = retrieval_metrics(img, txt, ks=(1, 5))
    for k in (1, 5):
        assert f"i2t_recall@{k}" in m
        assert f"t2i_recall@{k}" in m
        assert f"mean_recall@{k}" in m


def test_recall_at_k_rejects_non_square():
    try:
        recall_at_k(torch.randn(3, 4), 1)
    except ValueError:
        return
    raise AssertionError("expected ValueError on non square scores")
