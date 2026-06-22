"""Recall at k retrieval metrics for cross modal search.

Given image and text embeddings where row i of each is a matched pair, we rank
every text against a query image (and the reverse) by cosine similarity. Recall
at k counts a query as a hit when its true partner lands within the top k ranked
candidates.
"""

from __future__ import annotations

from typing import Dict, Iterable

import torch

from .losses import similarity_matrix


def recall_at_k(scores: torch.Tensor, k: int) -> float:
    """Recall at k from a square query by candidate score matrix.

    Row i is a query, column j is a candidate, and the matched candidate for
    query i sits at column i (the diagonal). A query counts as a hit when its
    diagonal entry is among the k highest scoring columns of its row.

    Args:
        scores: tensor of shape (N, N), higher means more similar.
        k: cutoff rank, at least 1.

    Returns:
        Fraction of queries whose true match falls in the top k, in [0, 1].
    """
    if scores.dim() != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError("scores must be a square (N, N) matrix")
    n = scores.shape[0]
    if k < 1:
        raise ValueError("k must be at least 1")
    k = min(k, n)

    # Rank of the true (diagonal) score within each row. A query is a hit when
    # the count of candidates scoring strictly higher than the true match is
    # less than k.
    true_scores = scores.diagonal().unsqueeze(1)
    higher = (scores > true_scores).sum(dim=1)
    hits = (higher < k).float()
    return hits.mean().item()


def retrieval_metrics(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    ks: Iterable[int] = (1, 5, 10),
    normalize: bool = True,
) -> Dict[str, float]:
    """Compute recall at k in both retrieval directions plus the mean.

    Args:
        image_embeds: tensor of shape (N, D).
        text_embeds: tensor of shape (N, D).
        ks: cutoff ranks to report.
        normalize: L2 normalize before computing cosine similarity.

    Returns:
        A dict with keys ``i2t_recall@{k}``, ``t2i_recall@{k}`` and
        ``mean_recall@{k}`` for each k.
    """
    i2t = similarity_matrix(image_embeds, text_embeds, 1.0, normalize)
    t2i = i2t.t()

    out: Dict[str, float] = {}
    for k in ks:
        r_i2t = recall_at_k(i2t, k)
        r_t2i = recall_at_k(t2i, k)
        out[f"i2t_recall@{k}"] = r_i2t
        out[f"t2i_recall@{k}"] = r_t2i
        out[f"mean_recall@{k}"] = 0.5 * (r_i2t + r_t2i)
    return out
