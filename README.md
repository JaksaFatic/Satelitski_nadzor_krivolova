# Satelitski nadzor ribolovnih aktivnosti primjenom dubokog učenja

Autor: Jakša Fatić (RA 181/2023)

Sistem detektuje brodove na satelitskim snimcima, klasifikuje ih po tipu i
generiše upozorenje ako se ribarski brod nalazi u zaštićenoj zoni.

## Struktura projekta

```
satelitski-nadzor/
├── config.py                      # Sve putanje i hiperparametri
├── requirements.txt
├── data/
│   ├── airbus/                    # Airbus Ship Detection (detekcija)
│   ├── fgsc23/                    # FGSC-23 (klasifikacija)
│   └── zones/protected_zones.geojson   # Zaštićene zone (uključeno!)
├── src/
│   ├── utils/
│   │   ├── rle.py                 # Dekodiranje/kodiranje RLE maski
│   │   └── viz.py                 # Crtanje slika + maski
│   ├── detection/                 # FAZA 2 — U-Net segmentacija
│   │   ├── unet.py                #   arhitektura
│   │   ├── losses.py              #   BCE+Dice loss, IoU/F1 metrike
│   │   ├── dataset.py             #   učitavanje Airbus (slika, maska)
│   │   ├── train.py               #   trening petlja
│   │   └── infer.py               #   maska -> isjecanje brodova
│   ├── classification/            # FAZA 1 — ResNet-18 klasifikacija
│   │   ├── dataset.py
│   │   ├── model.py
│   │   ├── train.py
│   │   └── infer.py               #   isječak -> klasa
│   └── geolocation/               # FAZA 3 — provjera zona
│       └── check_zones.py         #   point-in-polygon + sezonske zabrane
├── notebooks/
│   └── 00_explore_data.py         # FAZA 0 — upoznavanje podataka
├── scripts/
│   ├── make_dummy_data.py         # sintetički podaci za brzi test
│   └── run_pipeline.py            # CIJELI pipeline (det -> klas -> geo)
└── outputs/                       # grafici, checkpointi, upozorenja
```

## Instalacija

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Brzi test SA LAŽNIM PODACIMA (bez skidanja 30 GB)

Da provjeriš da cijeli sistem radi, bez pravih podataka:

```bash
# 1. Generiši sintetičke podatke
python -m scripts.make_dummy_data

# 2. (opciono) Pogledaj podatke — Faza 0
python notebooks/00_explore_data.py

# 3. Treniraj detekciju (U-Net)
python -m src.detection.train

# 4. Treniraj klasifikaciju (ResNet-18)
python -m src.classification.train

# 5. Pokreni CIJELI pipeline na jednoj slici
python -m scripts.run_pipeline \
    --image data/airbus/train_v2/dummy_0000.png \
    --lat 42.05 --lon 19.05 --date 2024-06-15
```

Rezultati (maske, konfuziona matrica, anotirana slika, `alerts.json`) idu u `outputs/`.

> Napomena: sintetički podaci služe SAMO da provjeriš da sve radi. Modeli
> neće davati smislene rezultate dok ne ubaciš prave podatke.

## Prelazak na PRAVE podatke

1. **Airbus** (detekcija) — skini sa Kaggle-a i rasporedi:
   ```
   data/airbus/train_v2/                      # slike (.jpg)
   data/airbus/train_ship_segmentations_v2.csv
   ```
2. **FGSC-23** (klasifikacija) — rasporedi u:
   ```
   data/fgsc23/train/<klasa>/*.jpg
   data/fgsc23/test/<klasa>/*.jpg
   ```
   Provjeri stvarne nazive klasa i ažuriraj `FISHING_VESSEL_CLASSES` u `config.py`.
3. Isti koraci 2–5 kao gore, samo sa pravim slikama.

## Važne napomene

- **GPU:** U-Net na 768px traži jak GPU. Preporuka — treniraj na Kaggle-u
  (~30h GPU nedjeljno, Airbus je već tamo). U `config.py` promijeni samo putanje.
- **RAM:** ako pukne memorija, smanji `DET_BATCH_SIZE` ili `DET_INPUT_SIZE` u `config.py`.
- **GPS koordinate:** provjeri da li Airbus slike zaista imaju koordinate.
  Ako ne, geolokaciju demonstriraš ručno dodijeljenim koordinatama (kao u pipeline-u).
- **Zone:** `data/zones/protected_zones.geojson` sadrži primjer zona kod Bara
  i Ulcinja. Dodaj prave MPA zone po potrebi.

## Mapa faza

| Faza | Šta | Fajlovi |
|------|-----|---------|
| 0 | Upoznavanje podataka | `notebooks/00_explore_data.py` |
| 1 | Klasifikacija (ResNet-18) | `src/classification/` |
| 2 | Detekcija (U-Net) | `src/detection/` |
| 3 | Geolokacija + spajanje | `src/geolocation/`, `scripts/run_pipeline.py` |
