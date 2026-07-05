"""
FAZA 2 — Trening U-Net modela za detekciju brodova.

Pokretanje (iz korijena projekta):
    python -m src.detection.train

Snima:
  - outputs/unet_airbus.pth   (težine)
  - ispisuje loss, IoU i F1 po epohi
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

import config
from src.detection.dataset import AirbusDataset
from src.detection.losses import BCEDiceLoss, f1_score, iou_score
from src.detection.unet import UNet


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, total_iou, total_f1, n = 0.0, 0.0, 0.0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        for images, masks in tqdm(loader, desc="  " + ("trening" if train else "val"), leave=False):
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss = criterion(logits, masks)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            bs = images.size(0)
            total_loss += loss.item() * bs
            total_iou += iou_score(logits, masks, config.DET_THRESHOLD) * bs
            total_f1 += f1_score(logits, masks, config.DET_THRESHOLD) * bs
            n += bs

    return total_loss / n, total_iou / n, total_f1 / n


def main(epochs: int = config.DET_EPOCHS):
    config.ensure_dirs()
    device = config.DEVICE
    print(f"Uređaj: {device}")

    if not config.AIRBUS_MASKS_CSV.exists():
        print(f"[!] Ne nalazim: {config.AIRBUS_MASKS_CSV}. Postavi Airbus podatke.")
        return

    ds = AirbusDataset(config.AIRBUS_MASKS_CSV, config.AIRBUS_IMAGES, only_ships=True)
    print(f"Slika sa brodovima: {len(ds)}")

    # 80/20 podjela na trening/validaciju
    n_val = max(1, int(0.2 * len(ds)))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(config.SEED))

    train_loader = DataLoader(train_ds, batch_size=config.DET_BATCH_SIZE, shuffle=True,
                              num_workers=config.NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=config.DET_BATCH_SIZE, shuffle=False,
                            num_workers=config.NUM_WORKERS)

    model = UNet(in_ch=3, out_ch=1).to(device)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.DET_LR)

    best_iou = 0.0
    for epoch in range(1, epochs + 1):
        tr_loss, tr_iou, tr_f1 = run_epoch(model, train_loader, criterion, optimizer, device, True)
        va_loss, va_iou, va_f1 = run_epoch(model, val_loader, criterion, optimizer, device, False)
        print(f"Epoha {epoch}/{epochs}  "
              f"train: loss={tr_loss:.4f} IoU={tr_iou:.3f} | "
              f"val: loss={va_loss:.4f} IoU={va_iou:.3f} F1={va_f1:.3f}")

        if va_iou >= best_iou:
            best_iou = va_iou
            torch.save({"model_state": model.state_dict()}, config.DET_CKPT)

    print(f"Najbolji val IoU: {best_iou:.3f}. Model sačuvan: {config.DET_CKPT}")


if __name__ == "__main__":
    main()
