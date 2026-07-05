"""
Generator SINTETIČKIH podataka za brzi test cijelog sistema.

NIJE za treniranje pravog modela — služi samo da provjeriš da cijeli pipeline
(detekcija -> klasifikacija -> geolokacija) radi od kraja do kraja, bez skidanja
30 GB Airbus podataka. Kad ubaciš prave podatke, isti kod radi.

Pravi:
  - data/airbus/train_v2/*.png              (lažne satelitske slike)
  - data/airbus/train_ship_segmentations_v2.csv  (RLE maske u Airbus formatu)
  - data/fgsc23/train/<klasa>/*.png  i  test/<klasa>/*.png  (lažni isječci)

Pokretanje:
    python -m scripts.make_dummy_data
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from PIL import Image

import config
from src.utils.rle import rle_encode

RNG = np.random.default_rng(config.SEED)


def _make_sea_image(size: int) -> np.ndarray:
    """Tamnoplava 'morska' pozadina sa malo šuma."""
    base = np.array([20, 40, 80], dtype=np.float32)
    img = np.tile(base, (size, size, 1))
    img += RNG.normal(0, 8, (size, size, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def _add_ship(img: np.ndarray, mask: np.ndarray):
    """Doda jedan svijetli pravougaonik ('brod') i upiše ga u masku."""
    H, W = mask.shape
    w, h = RNG.integers(15, 40), RNG.integers(6, 14)
    x, y = RNG.integers(0, W - w), RNG.integers(0, H - h)
    color = RNG.integers(160, 230)
    img[y:y+h, x:x+w] = color
    mask[y:y+h, x:x+w] = 1


def make_airbus(n_images: int = 30, ships_max: int = 3):
    img_dir = config.AIRBUS_IMAGES
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n_images):
        image_id = f"dummy_{i:04d}.png"
        img = _make_sea_image(config.IMG_SIZE)
        mask = np.zeros((config.IMG_SIZE, config.IMG_SIZE), dtype=np.uint8)

        n_ships = RNG.integers(0, ships_max + 1)  # neke slike bez broda (kao pravi Airbus)
        if n_ships == 0:
            rows.append({"ImageId": image_id, "EncodedPixels": np.nan})
        else:
            for _ in range(n_ships):
                single = np.zeros_like(mask)
                _add_ship(img, single)
                mask |= single
                rows.append({"ImageId": image_id, "EncodedPixels": rle_encode(single)})

        Image.fromarray(img).save(img_dir / image_id)

    pd.DataFrame(rows).to_csv(config.AIRBUS_MASKS_CSV, index=False)
    print(f"Airbus (dummy): {n_images} slika -> {config.AIRBUS_IMAGES}")


def make_fgsc(per_class: int = 20):
    # Male klase; 'fishing_vessel' je bitna da pipeline okine upozorenje
    classes = ["fishing_vessel", "tanker", "container", "passenger", "military"]
    for split, n in [("train", per_class), ("test", max(4, per_class // 4))]:
        for cls in classes:
            d = config.FGSC_DIR / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                # Svaka klasa ima drugačiju dominantnu boju da model ima šta da nauči
                tint = np.array([
                    (200, 80, 80), (80, 200, 80), (80, 80, 200),
                    (200, 200, 80), (150, 150, 150)
                ][classes.index(cls)], dtype=np.float32)
                patch = np.tile(tint, (64, 64, 1)) + RNG.normal(0, 20, (64, 64, 3))
                patch = np.clip(patch, 0, 255).astype(np.uint8)
                Image.fromarray(patch).save(d / f"{cls}_{i:03d}.png")
    print(f"FGSC-23 (dummy): {len(classes)} klasa -> {config.FGSC_DIR}")


def main():
    make_airbus()
    make_fgsc()
    print("\nGotovo. Sada možeš pokrenuti trening i pipeline na lažnim podacima.")


if __name__ == "__main__":
    main()
