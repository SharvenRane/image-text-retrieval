"""Contrastive losses for cross modal retrieval.

The core objective is the symmetric InfoNCE loss used by CLIP. Given a batch of
N image embeddings and N text embeddings where index i of each is a matched
pair, we build the N by N similarity matrix of cosine similarities scaled by a
temperature. The diagonal holds the matched scores. We then apply cross entropy
in both directions, image to text and text to image, and average the two terms.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Return x with each row scaled to unit L2 norm."""
    norm = x.norm(dim=-1, keepdim=True).clamp_min(eps)
    return x / norm


def similarity_matrix(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    logit_scale: float = 1.0,
    normalize: bool = True,
) -> torch.Tensor:
    """Build the scaled image to text similarity matrix.

    Args:
        image_embeds: tensor of shape (N, D).
        text_embeds: tensor of shape (N, D).
        logit_scale: multiplier applied to the cosine similarities. In CLIP this
            is the exponential of a learned temperature parameter.
        normalize: when True the embeddings are L2 normalized first so the dot
            product equals the cosine similarity.

    Returns:
        Tensor of shape (N, N). Entry (i, j) is the scaled similarity between
        image i and text j.
    """
    if image_embeds.shape != text_embeds.shape:
        raise ValueError(
            f"shape mismatch: image {tuple(image_embeds.shape)} vs "
            f"text {tuple(text_embeds.shape)}"
        )
    if image_embeds.dim() != 2:
        raise ValueError("expected 2D embeddings of shape (N, D)")

    if normalize:
        image_embeds = _l2_normalize(image_embeds)
        text_embeds = _l2_normalize(text_embeds)

    return logit_scale * image_embeds @ text_embeds.t()


def info_nce_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    logit_scale: float = 1.0,
    normalize: bool = True,
) -> torch.Tensor:
    """One directional InfoNCE loss treating images as queries over texts.

    The correct text for image i sits at column i, so the target label for row i
    is simply i. This is plain cross entropy over the rows of the similarity
    matrix.
    """
    logits = similarity_matrix(image_embeds, text_embeds, logit_scale, normalize)
    targets = torch.arange(logits.shape[0], device=logits.device)
    return F.cross_entropy(logits, targets)


def clip_contrastive_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    logit_scale: float = 1.0,
    normalize: bool = True,
) -> torch.Tensor:
    """Symmetric InfoNCE loss averaged over both retrieval directions.

    Args:
        image_embeds: tensor of shape (N, D).
        text_embeds: tensor of shape (N, D).
        logit_scale: multiplier on the cosine similarities.
        normalize: L2 normalize embeddings before the dot product.

    Returns:
        A scalar tensor. Lower means matched pairs score higher relative to the
        mismatched pairs in the batch.
    """
    logits = similarity_matrix(image_embeds, text_embeds, logit_scale, normalize)
    targets = torch.arange(logits.shape[0], device=logits.device)
    # logits is the image to text view. Its transpose is the text to image view.
    loss_i2t = F.cross_entropy(logits, targets)
    loss_t2i = F.cross_entropy(logits.t(), targets)
    return 0.5 * (loss_i2t + loss_t2i)
