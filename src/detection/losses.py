"""
FAZA 2 — Loss funkcije i metrike za segmentaciju.

Koristimo kombinaciju:
  - BCE (Binary Cross-Entropy): standardni loss po pikselu
  - Dice loss: dobar za disbalans (brodovi zauzimaju mali dio slike)
Kombinacija daje stabilniju obuku od bilo koje pojedinačno.

Metrike:
  - IoU (Intersection over Union): koliko se predikcija poklapa sa istinom
  - F1 (Dice koeficijent): sličan IoU, blaži prema greškama
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """1 - Dice koeficijent. logits su sirovi izlaz mreže (prije sigmoida)."""
    probs = torch.sigmoid(logits)
    probs = probs.view(probs.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    inter = (probs * targets).sum(dim=1)
    union = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2 * inter + eps) / (union + eps)
    return 1 - dice.mean()


class BCEDiceLoss(nn.Module):
    """Kombinovani loss: BCE + Dice."""

    def __init__(self, bce_weight: float = 0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight

    def forward(self, logits, targets):
        return self.bce_weight * self.bce(logits, targets) + \
               (1 - self.bce_weight) * dice_loss(logits, targets)


@torch.no_grad()
def iou_score(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5,
              eps: float = 1e-6) -> float:
    """IoU na binarizovanim predikcijama."""
    preds = (torch.sigmoid(logits) > threshold).float()
    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    inter = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1) - inter
    iou = (inter + eps) / (union + eps)
    return iou.mean().item()


@torch.no_grad()
def f1_score(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5,
             eps: float = 1e-6) -> float:
    """F1 / Dice koeficijent na binarizovanim predikcijama."""
    preds = (torch.sigmoid(logits) > threshold).float()
    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    inter = (preds * targets).sum(dim=1)
    denom = preds.sum(dim=1) + targets.sum(dim=1)
    f1 = (2 * inter + eps) / (denom + eps)
    return f1.mean().item()
