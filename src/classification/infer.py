"""
FAZA 1 (inferenca) — Klasifikuje jedan isječak broda u jednu od 23 klase.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

import config
from src.classification.dataset import get_transforms
from src.classification.model import build_resnet18


def load_classifier(ckpt_path: Path = config.CLS_CKPT, device: str = config.DEVICE):
    ckpt = torch.load(ckpt_path, map_location=device)
    classes = ckpt["classes"]
    model = build_resnet18(num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, classes


@torch.no_grad()
def classify_crop(model, classes, crop: np.ndarray, device: str = config.DEVICE):
    """
    crop: RGB numpy niz (H, W, 3). Vraća (naziv_klase, confidence).
    """
    tfm = get_transforms(train=False)
    tensor = tfm(Image.fromarray(crop)).unsqueeze(0).to(device)
    probs = torch.softmax(model(tensor), dim=1)[0]
    idx = int(probs.argmax())
    return classes[idx], float(probs[idx])
