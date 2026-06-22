"""Synthetic paired embeddings for testing cross modal retrieval.

No large model download is needed. Each pair shares a latent vector, and the
image and text views are noisy projections of that shared latent. Turning the
noise down makes the two views nearly identical so retrieval becomes easy, while
turning it up makes the pairs hard to tell apart.
"""

from __future__ import annotations

from typing import Tuple

import torch


def make_synthetic_pairs(
    n: int = 64,
    dim: int = 32,
    noise: float = 0.1,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate n matched image and text embedding pairs.

    A shared latent vector is drawn per pair. The image and text embeddings are
    that latent plus independent Gaussian noise scaled by ``noise``. With small
    noise the matched pair is by far the nearest neighbour of each query; with
    large noise the views drift apart and retrieval gets harder.

    Args:
        n: number of pairs (batch size).
        dim: embedding dimension.
        noise: standard deviation of the per view Gaussian noise.
        seed: random seed for reproducibility.
        device: torch device for the returned tensors.

    Returns:
        A tuple ``(image_embeds, text_embeds)`` each of shape (n, dim).
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if dim < 1:
        raise ValueError("dim must be at least 1")
    if noise < 0:
        raise ValueError("noise must be non negative")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    latent = torch.randn(n, dim, generator=gen)
    image = latent + noise * torch.randn(n, dim, generator=gen)
    text = latent + noise * torch.randn(n, dim, generator=gen)
    return image.to(device), text.to(device)
