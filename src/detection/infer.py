"""
FAZA 2 -> FAZA 1 (karika) — Inferenca detekcije.

Uzme sliku, propusti je kroz U-Net, dobije masku, pa iz maske izvuče
pravougaonike (bounding box) oko svakog broda i isječe ih iz originalne slike.
Isječci se dalje šalju klasifikatoru (ResNet-18).
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

import config
from src.detection.unet import UNet


def load_detector(ckpt_path: Path = config.DET_CKPT, device: str = config.DEVICE) -> UNet:
    model = UNet(in_ch=3, out_ch=1).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


@torch.no_grad()
def predict_mask(model: UNet, image: np.ndarray, device: str = config.DEVICE) -> np.ndarray:
    """
    image: RGB numpy niz (H, W, 3). Vraća binarnu masku (H, W) u ORIGINALNOJ rezoluciji.
    """
    h, w = image.shape[:2]
    resized = cv2.resize(image, (config.DET_INPUT_SIZE, config.DET_INPUT_SIZE))
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)

    logits = model(tensor)
    prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
    mask_small = (prob > config.DET_THRESHOLD).astype(np.uint8)
    # Vrati na originalnu rezoluciju
    return cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)


def extract_ships(image: np.ndarray, mask: np.ndarray, pad: int = 4):
    """
    Iz maske izvuče bounding box-ove i isječe brodove iz originalne slike.

    Vraća listu dict-ova: {crop, bbox=(x, y, w, h), centroid=(cx, cy)}.
    """
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    ships = []
    H, W = mask.shape
    for i in range(1, num):  # 0 je pozadina
        area = stats[i, cv2.CC_STAT_AREA]
        if area < config.DET_MIN_SHIP_AREA:
            continue
        x, y, w, h = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                      stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        # Malo proširi okvir pa isijeci
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        crop = image[y0:y1, x0:x1]
        ships.append({
            "crop": crop,
            "bbox": (x0, y0, x1 - x0, y1 - y0),
            "centroid": tuple(centroids[i]),
        })
    return ships


def detect_from_path(model: UNet, image_path: Path):
    """Pomoćna: učita sliku sa diska, vrati (image, mask, ships)."""
    image = np.array(Image.open(image_path).convert("RGB"))
    mask = predict_mask(model, image)
    ships = extract_ships(image, mask)
    return image, mask, ships
