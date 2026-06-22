# image-text-retrieval

Cross modal image text retrieval built around a CLIP style contrastive
objective. The repo implements the symmetric InfoNCE loss over a batch of image
and text embeddings, plus recall at k metrics for ranking one modality against
the other. Everything runs on CPU with synthetic paired embeddings, so there is
no large model to download.

## The idea

In a retrieval setup you have N images and N captions where image i belongs with
caption i. You embed both sides into the same vector space and want the matched
pair to score higher than any of the mismatched pairs in the batch.

The InfoNCE loss makes that happen. We L2 normalize the embeddings, build the
N by N matrix of cosine similarities, and scale it by a temperature. The matched
scores land on the diagonal. Cross entropy over each row pushes image i toward
caption i, cross entropy over each column does the reverse, and CLIP averages the
two directions. That symmetric average is what `clip_contrastive_loss` returns.

At evaluation time we rank candidates by cosine similarity. Recall at k asks how
often the true partner of a query lands in the top k results, reported for image
to text, text to image, and the mean of both.

## Layout

```
src/
  losses.py    similarity matrix, one directional InfoNCE, symmetric CLIP loss
  metrics.py   recall at k and a retrieval_metrics summary
  data.py      synthetic paired embeddings with a tunable noise knob
tests/
  test_losses.py
  test_metrics.py
```

## Synthetic data

`make_synthetic_pairs` draws one shared latent vector per pair, then forms the
image view and the text view by adding independent Gaussian noise. Small noise
keeps the two views close so the matched pair is the obvious nearest neighbour.
Large noise pulls them apart and retrieval gets hard. That one knob lets the
tests check both the easy regime and the hard regime without any real data.

## Usage

```python
import torch
from src.data import make_synthetic_pairs
from src.losses import clip_contrastive_loss
from src.metrics import retrieval_metrics

img, txt = make_synthetic_pairs(n=256, dim=64, noise=0.05, seed=42)

loss = clip_contrastive_loss(img, txt, logit_scale=10.0)
metrics = retrieval_metrics(img, txt, ks=(1, 5, 10))
print(loss.item(), metrics["mean_recall@1"])
```

## What a run actually produces

With 256 well aligned pairs (noise 0.05, logit_scale 10) a fresh run gave an
aligned loss of about 0.026 and mean recall at 1, 5 and 10 all equal to 1.0. The
same batch built with noise 1.5 instead pushed the loss up to about 3.37 and
mean recall at 1 down to roughly 0.34. So the loss tracks alignment and recall
collapses once the two views stop agreeing, which is the behavior you want.

These numbers come from this repo's own synthetic generator. There is no public
benchmark here and none is claimed.

## Tests

```
python -m pytest tests/ -q
```

The suite checks behavior rather than fixed outputs: the loss is lower for
matched pairs than for shuffled pairs and approaches its optimum when the two
modalities are identical, the symmetric loss equals the average of the two one
directional losses, recall at 1 is high for clearly aligned pairs and near chance
for unrelated ones, and recall at k is monotone in k. A full run is 16 tests on
CPU in about a second.
