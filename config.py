"""
Centralna konfiguracija projekta.

Sve putanje i hiperparametri su na jednom mjestu. Ako preseliš projekat na
Kaggle, ovdje mijenjaš samo putanje, ništa drugo.
"""

from pathlib import Path

import torch

# --- Putanje ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"

# Airbus Ship Detection (detekcija)
AIRBUS_DIR = DATA_DIR / "airbus"
AIRBUS_IMAGES = AIRBUS_DIR / "train_v2"
AIRBUS_MASKS_CSV = AIRBUS_DIR / "train_ship_segmentations_v2.csv"
IMG_SIZE = 768  # Airbus slike su 768x768

# FGSC-23 (klasifikacija)
FGSC_DIR = DATA_DIR / "fgsc23"
FGSC_TRAIN = FGSC_DIR / "train"
FGSC_TEST = FGSC_DIR / "test"

# Zaštićene zone (geolokacija)
ZONES_DIR = DATA_DIR / "zones"
ZONES_GEOJSON = ZONES_DIR / "protected_zones.geojson"

# Checkpointi modela
DET_CKPT = OUTPUTS_DIR / "unet_airbus.pth"
CLS_CKPT = OUTPUTS_DIR / "resnet18_fgsc23.pth"

# --- Uređaj ----------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Hiperparametri: klasifikacija (Faza 1) --------------------------------
CLS_NUM_CLASSES = 23
CLS_BATCH_SIZE = 32
CLS_EPOCHS = 10
CLS_LR = 1e-3
CLS_INPUT_SIZE = 224  # ResNet-18 očekuje 224x224

# --- Hiperparametri: detekcija (Faza 2) ------------------------------------
DET_INPUT_SIZE = 256   # Airbus je 768; smanjujemo radi brzine/memorije
DET_BATCH_SIZE = 8
DET_EPOCHS = 20
DET_LR = 1e-4
DET_THRESHOLD = 0.5    # prag iznad kojeg piksel smatramo brodom
DET_MIN_SHIP_AREA = 20 # ignoriši detekcije manje od ovoliko piksela (šum)

# --- Pipeline (Faza 3) -----------------------------------------------------
# Nazivi klasa koje tretiramo kao "ribarski brod". Prilagodi stvarnim
# nazivima iz FGSC-23 kad ga skineš.
FISHING_VESSEL_CLASSES = {"fishing_vessel", "fishing", "fishing boat", "Fishing"}

# --- Ostalo ----------------------------------------------------------------
SEED = 42
NUM_WORKERS = 2


def ensure_dirs() -> None:
    """Napravi izlazne foldere ako ne postoje."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
