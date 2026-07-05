import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

from shapely.geometry import Point, shape

import config


@dataclass
class Alert:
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
        self.zones = [(shape(feat["geometry"]), feat.get("properties", {}))
                      for feat in gj["features"]]

    def _ban_active(self, props: dict, date: str) -> bool:
        if not props.get("seasonal", False):
            return True  # stalna zaštita
        month = datetime.fromisoformat(date).month
        start, end = props.get("ban_start", 1), props.get("ban_end", 12)
        if start <= end:
            return start <= month <= end
        return month >= start or month <= end

    def check(self, lat: float, lon: float, date: str):
        pt = Point(lon, lat)
        for poly, props in self.zones:
            if poly.contains(pt) and self._ban_active(props, date):
                return props.get("name", "Nepoznata zona")
        return None


def make_alert(image_id, lat, lon, date, zone_name, vessel_class, confidence) -> Alert:
    return Alert(image_id, lat, lon, date, zone_name, vessel_class, confidence)


if __name__ == "__main__":
    zones = ProtectedZones()
    test_lat, test_lon, test_date = 42.05, 19.05, "2024-06-15"
    hit = zones.check(test_lat, test_lon, test_date)
    print(f"Tačka ({test_lat}, {test_lon}) na {test_date} -> zona: {hit}")
