"""
FAZA 2 — Dataset za segmentaciju (Airbus).

Vraća parove (slika, maska), oboje smanjeno na DET_INPUT_SIZE radi brzine.
Podrazumijevano filtrira SAMO slike koje imaju bar jedan brod (only_ships=True),
jer ~78% Airbus slika nema broda i inače bi model naučio da uvijek vraća "more".
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

import config
from src.utils.rle import masks_to_single


class AirbusDataset(Dataset):
    def __init__(self, csv_path: Path, images_dir: Path, size: int = config.DET_INPUT_SIZE,
                 only_ships: bool = True):
        self.images_dir = Path(images_dir)
        self.size = size

        df = pd.read_csv(csv_path)
        # Grupiši RLE maske po slici (jedna slika može imati više brodova)
        grouped = df.groupby("ImageId")["EncodedPixels"].apply(
            lambda rles: [r for r in rles if isinstance(r, str)]
        )
        if only_ships:
            grouped = grouped[grouped.map(len) > 0]
        self.items = list(grouped.items())  # [(image_id, [rle, rle, ...]), ...]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        image_id, rles = self.items[idx]

        # Slika -> tensor [3, size, size], skalirano na [0,1]
        img = Image.open(self.images_dir / image_id).convert("RGB").resize(
            (self.size, self.size), Image.BILINEAR
        )
        img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

        # Maska -> spoji sve brodove u jednu, pa smanji na istu dimenziju
        mask = masks_to_single(rles, shape=(config.IMG_SIZE, config.IMG_SIZE))
        mask = Image.fromarray(mask * 255).resize((self.size, self.size), Image.NEAREST)
        mask = (torch.from_numpy(np.array(mask)) > 127).float().unsqueeze(0)  # [1, size, size]

        return img, mask
