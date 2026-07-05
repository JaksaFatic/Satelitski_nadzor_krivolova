"""
FAZA 3 — Geolokacijska provjera zaštićenih zona.

Za brod klasifikovan kao ribarski, provjerava da li su njegove GPS koordinate
unutar zaštićene morske zone, uzimajući u obzir i datum (sezonske zabrane).
Ako jeste -> generiše upozorenje.

Zone se učitavaju iz GeoJSON fajla (data/zones/protected_zones.geojson).
Svaka zona u properties može imati:
  - name:        naziv zone
  - seasonal:    true/false (da li je zabrana samo u dijelu godine)
  - ban_start:   početni mjesec zabrane (1-12), samo ako je seasonal
  - ban_end:     krajnji mjesec zabrane (1-12), samo ako je seasonal

Koristi shapely (lagan) za point-in-polygon. geopandas/folium nisu obavezni.
"""

import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

from shapely.geometry import Point, shape

import config


@dataclass
class Alert:
    """Upozorenje za sumnjivi ribarski brod u zaštićenoj zoni."""
    image_id: str
    lat: float
    lon: float
    date: str
    zone_name: str
    vessel_class: str
    confidence: float

    def to_dict(self):
        return asdict(self)


class ProtectedZones:
    def __init__(self, geojson_path: Path = config.ZONES_GEOJSON):
        with open(geojson_path, "r", encoding="utf-8") as f:
            gj = json.load(f)
        # Lista (shapely_polygon, properties)
        self.zones = [(shape(feat["geometry"]), feat.get("properties", {}))
                      for feat in gj["features"]]

    def _ban_active(self, props: dict, date: str) -> bool:
        """Da li je zabrana aktivna na dati datum (uzima u obzir sezonalnost)."""
        if not props.get("seasonal", False):
            return True  # stalna zaštita
        month = datetime.fromisoformat(date).month
        start, end = props.get("ban_start", 1), props.get("ban_end", 12)
        if start <= end:
            return start <= month <= end
        # zabrana koja prelazi Novu godinu (npr. nov-feb)
        return month >= start or month <= end

    def check(self, lat: float, lon: float, date: str):
        """
        Vraća naziv zone ako je tačka unutar aktivne zabrane, inače None.
        Pažnja: GeoJSON koordinate su [lon, lat].
        """
        pt = Point(lon, lat)
        for poly, props in self.zones:
            if poly.contains(pt) and self._ban_active(props, date):
                return props.get("name", "Nepoznata zona")
        return None


def make_alert(image_id, lat, lon, date, zone_name, vessel_class, confidence) -> Alert:
    return Alert(image_id, lat, lon, date, zone_name, vessel_class, confidence)


if __name__ == "__main__":
    # Brzi test na primjeru koordinata (mora postojati geojson)
    zones = ProtectedZones()
    test_lat, test_lon, test_date = 42.05, 19.05, "2024-06-15"
    hit = zones.check(test_lat, test_lon, test_date)
    print(f"Tačka ({test_lat}, {test_lon}) na {test_date} -> zona: {hit}")
