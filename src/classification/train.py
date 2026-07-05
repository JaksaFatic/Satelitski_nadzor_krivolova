"""
FAZA 1 — Trening ResNet-18 klasifikatora na FGSC-23.

Pokretanje (iz korijena projekta):
    python src/classification/train.py

Na kraju sačuva:
  - outputs/resnet18_fgsc23.pth        (težine modela)
  - outputs/confusion_matrix.png       (konfuziona matrica)
  - ispiše accuracy + classification report u konzolu
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from tqdm import tqdm

import config
from src.classification.dataset import get_dataloaders
from src.classification.model import build_resnet18


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="  trening", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in tqdm(loader, desc="  eval", leave=False):
        images = images.to(device)
        preds = model(images).argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


def main():
    config.ensure_dirs()
    device = config.DEVICE
    print(f"Uređaj: {device}")

    if not config.FGSC_TRAIN.exists():
        print(f"[!] Ne nalazim trening podatke: {config.FGSC_TRAIN}")
        print("    Postavi FGSC-23 u data/fgsc23/ (vidi README).")
        return

    train_loader, test_loader, class_names = get_dataloaders()
    print(f"Klase ({len(class_names)}): {class_names}")

    model = build_resnet18(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.CLS_LR)

    # --- Trening ----------------------------------------------------------
    for epoch in range(1, config.CLS_EPOCHS + 1):
        loss, acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Epoha {epoch}/{config.CLS_EPOCHS}  loss={loss:.4f}  train_acc={acc:.3f}")

    # --- Evaluacija -------------------------------------------------------
    y_true, y_pred = evaluate(model, test_loader, device)
    print("\n=== Rezultati na test skupu ===")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    # --- Konfuziona matrica ----------------------------------------------
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(12, 12))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, xticks_rotation="vertical", colorbar=False
    )
    plt.tight_layout()
    cm_path = config.OUTPUTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=100, bbox_inches="tight")
    print(f"Konfuziona matrica sačuvana: {cm_path}")

    # --- Snimi model ------------------------------------------------------
    ckpt = config.OUTPUTS_DIR / "resnet18_fgsc23.pth"
    torch.save({"model_state": model.state_dict(), "classes": class_names}, ckpt)
    print(f"Model sačuvan: {ckpt}")


if __name__ == "__main__":
    main()
