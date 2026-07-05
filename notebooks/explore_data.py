import sys
from pathlib import Path

# Omogući import iz src/ bez instalacije paketa
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import config
from src.utils.rle import rle_decode
from src.utils.viz import show_grid


def main() -> None:
    config.ensure_dirs()

    if not config.AIRBUS_MASKS_CSV.exists():
        print(f"[!] Ne nalazim CSV: {config.AIRBUS_MASKS_CSV}")
        print("    Postavi Airbus podatke u data/airbus/ (vidi README).")
        return

    df = pd.read_csv(config.AIRBUS_MASKS_CSV)
    print(f"Ukupno redova u CSV-u: {len(df):,}")
    print(df.head(), "\n")

    mask_col = "EncodedPixels"
    has_ship = df[mask_col].notna()
    ships_per_image = df[has_ship].groupby("ImageId").size()
    n_with = df[has_ship]["ImageId"].nunique()
    n_without = df[~has_ship]["ImageId"].nunique()
    total_images = df["ImageId"].nunique()

    print(f"Ukupno jedinstvenih slika: {total_images:,}")
    print(f"  sa bar jednim brodom:   {n_with:,}  ({100*n_with/total_images:.1f}%)")
    print(f"  bez broda:              {n_without:,}  ({100*n_without/total_images:.1f}%)")
    if len(ships_per_image):
        print(f"Prosjek brodova po slici (kad ih ima): {ships_per_image.mean():.2f}")
        print(f"Maksimum brodova na jednoj slici:      {ships_per_image.max()}")

    if not config.AIRBUS_IMAGES.exists():
        print(f"\n[!] Ne nalazim folder sa slikama: {config.AIRBUS_IMAGES}")
        print("    Statistika je gotova, ali preskačem vizualizaciju.")
        return

    sample_ids = ships_per_image.sort_values(ascending=False).head(6).index.tolist()
    images, masks, titles = [], [], []
    for img_id in sample_ids:
        img_path = config.AIRBUS_IMAGES / img_id
        if not img_path.exists():
            continue
        img = np.array(Image.open(img_path).convert("RGB"))
        rles = df[df["ImageId"] == img_id][mask_col].dropna().tolist()
        mask = np.zeros((config.IMG_SIZE, config.IMG_SIZE), dtype=np.uint8)
        for rle in rles:
            mask |= rle_decode(rle, shape=(config.IMG_SIZE, config.IMG_SIZE))
        images.append(img)
        masks.append(mask)
        titles.append(f"{img_id}\n{len(rles)} brod(ova)")

    if images:
        show_grid(images, masks, titles, cols=3)
        out = config.OUTPUTS_DIR / "00_airbus_samples.png"
        plt.savefig(out, dpi=100, bbox_inches="tight")
        print(f"\nSačuvano: {out}")
    else:
        print("\n[!] Nisam našao nijednu sliku za prikaz.")


if __name__ == "__main__":
    main()
