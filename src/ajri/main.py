import json
from datetime import date
from pathlib import Path
from typing import TypedDict

import httpx


class City(TypedDict):
    name: str
    lat: float
    lon: float


cities: list[City] = [
    {"name": "Prishtine", "lat": 42.6629, "lon": 21.1655},
    {"name": "Gjilan", "lat": 42.4605, "lon": 21.4699},
    {"name": "Prizren", "lat": 42.2139, "lon": 20.7397},
    {"name": "Peje", "lat": 42.6593, "lon": 20.2887},
    {"name": "Mitrovice", "lat": 42.8914, "lon": 20.8660},
    {"name": "Ferizaj", "lat": 42.3702, "lon": 21.1553},
]


def main() -> None:
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    bronze_path = Path("data") / "bronze" / date.today().isoformat()
    bronze_path.mkdir(parents=True, exist_ok=True)

    for city in cities:
        params = {
            "latitude": city["lat"],
            "longitude": city["lon"],
            "hourly": ["pm10", "pm2_5"],
            # "past_days": 30,
            # "forecast_days": 0,
        }
        response = httpx.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        out = bronze_path / f"{city['name'].lower()}.json"
        out.write_text(json.dumps(data, indent=2), encoding="utf-8")


