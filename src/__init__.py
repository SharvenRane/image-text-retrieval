"""Cross modal image text retrieval with a CLIP style contrastive objective."""

from .losses import clip_contrastive_loss, info_nce_loss
from .metrics import recall_at_k, retrieval_metrics
from .data import make_synthetic_pairs

__all__ = [
    "clip_contrastive_loss",
    "info_nce_loss",
    "recall_at_k",
    "retrieval_metrics",
    "make_synthetic_pairs",
]
