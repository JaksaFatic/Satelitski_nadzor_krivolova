"""
GLAVNI PIPELINE — spaja sve tri komponente (specifikacija, poglavlje 3).

Za jednu satelitsku sliku:
  1. U-Net detektuje brodove -> maska -> isječci (bounding box)
  2. ResNet-18 klasifikuje svaki isječak u jednu od 23 klase
  3. Za svaki RIBARSKI brod, provjeri koordinate + datum protiv zaštićenih zona
  4. Ako je u zabranjenoj zoni -> generiši upozorenje

Pokretanje (iz korijena projekta):
    python -m scripts.run_pipeline --image data/airbus/train_v2/dummy_0000.png \\
        --lat 42.05 --lon 19.05 --date 2024-06-15

Izlaz:
  - outputs/pipeline_<ime>.png   (slika sa okvirima i oznakama)
  - outputs/alerts.json          (lista upozorenja)
  - ispis rezultata u konzolu
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

import config
from src.classification.infer import classify_crop, load_classifier
from src.detection.infer import detect_from_path, load_detector
from src.geolocation.check_zones import ProtectedZones, make_alert


def is_fishing(class_name: str) -> bool:
    return class_name.lower() in {c.lower() for c in config.FISHING_VESSEL_CLASSES}


def annotate(image: np.ndarray, results: list) -> np.ndarray:
    """Nacrta okvire i oznake na slici. Ribarski = crveno, ostalo = zeleno."""
    out = cv2.cvtColor(image.copy(), cv2.COLOR_RGB2BGR)
    for r in results:
        x, y, w, h = r["bbox"]
        color = (0, 0, 255) if r["fishing"] else (0, 200, 0)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        label = f"{r['class']} {r['confidence']:.2f}"
        cv2.putText(out, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, color, 1, cv2.LINE_AA)
    return out


def run(image_path: Path, lat: float, lon: float, date: str):
    config.ensure_dirs()
    device = config.DEVICE
    image_id = Path(image_path).name

    # Učitaj oba modela + zone
    detector = load_detector(device=device)
    classifier, classes = load_classifier(device=device)
    zones = ProtectedZones()

    # 1. Detekcija
    image, mask, ships = detect_from_path(detector, image_path)
    print(f"Detektovano brodova: {len(ships)}")

    # 2. + 3. Klasifikacija i geolokacija
    results, alerts = [], []
    for ship in ships:
        cls, conf = classify_crop(classifier, classes, ship["crop"], device)
        fishing = is_fishing(cls)
        results.append({"bbox": ship["bbox"], "class": cls,
                        "confidence": conf, "fishing": fishing})

        if fishing:
            # (U pravom sistemu bi se centroid preveo u lat/lon preko geolokacije
            #  snimka; ovdje koristimo koordinate cijelog snimka radi demonstracije.)
            zone = zones.check(lat, lon, date)
            if zone:
                alerts.append(make_alert(image_id, lat, lon, date, zone, cls, conf).to_dict())

    # Ispis
    for r in results:
        tag = "  <-- RIBARSKI" if r["fishing"] else ""
        print(f"  {r['class']:<16} conf={r['confidence']:.2f}{tag}")
    if alerts:
        print(f"\n!!! {len(alerts)} UPOZORENJE(A): ribarski brod u zaštićenoj zoni")
        for a in alerts:
            print(f"    zona: {a['zone_name']} | {a['date']} | ({a['lat']}, {a['lon']})")
    else:
        print("\nNema upozorenja.")

    # Sačuvaj rezultate
    annotated = annotate(image, results)
    out_img = config.OUTPUTS_DIR / f"pipeline_{Path(image_path).stem}.png"
    cv2.imwrite(str(out_img), annotated)
    with open(config.OUTPUTS_DIR / "alerts.json", "w", encoding="utf-8") as f:
        json.dump(alerts, f, ensure_ascii=False, indent=2)
    print(f"\nSačuvano: {out_img}  i  outputs/alerts.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, help="putanja do satelitske slike")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--date", required=True, help="datum snimka, npr. 2024-06-15")
    args = p.parse_args()
    run(Path(args.image), args.lat, args.lon, args.date)


if __name__ == "__main__":
    main()
