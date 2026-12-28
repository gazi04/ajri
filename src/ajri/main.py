import json
from datetime import date, datetime
from pathlib import Path
from typing import TypedDict
from zoneinfo import ZoneInfo

import httpx
import pandas as pd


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

HOURLY_VARS = ["pm10", "pm2_5", "nitrogen_dioxide", "ozone", "european_aqi"]
POLLUTANTS = ["pm10", "pm2_5", "no2", "o3", "european_aqi"]
MAX_PM2_5 = 1000
MAX_PM10 = 2000
MINIMUM_HOURS = 18
REASONS = [
    "DUPLICATE",
    "MISSING_VALUES",
    "NEGATIVE_VALUE",
    "OUT_OF_RANGE",
    "FUTURE_TIMESTAMP",
]


def _reject(
    df: pd.DataFrame, bad: pd.Series, reason: str, rejected: dict[str, dict[str, int]]
) -> pd.DataFrame:
    counts = df.loc[bad, "city"].value_counts()

    for city, count in counts.items():
        rejected[city][reason] += int(count)

    return df.loc[~bad]


def is_valid_response(data: dict) -> bool:
    if "hourly" not in data:
        return False

    if "time" not in data["hourly"]:
        return False

    if len(data["hourly"]["time"]) == 0:
        return False

    for v in HOURLY_VARS:
        if v not in data["hourly"]:
            return False

    return True


def read_latest_bronze(bronze_root: Path) -> dict[str, dict]:
    folders = [item for item in bronze_root.iterdir() if item.is_dir()]

    if len(folders) == 0:
        raise FileNotFoundError("No bronze runs found")

    latest = max(folders)

    result = {}
    for path in sorted(latest.glob("*.json")):
        result[path.stem] = json.loads(path.read_text(encoding="utf-8"))

    if len(result) == 0:
        raise FileNotFoundError(f"No JSON files in {latest}")

    return result


def extract_to_bronze(bronze_path: Path) -> None:
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    run_path = bronze_path / date.today().isoformat()
    run_path.mkdir(parents=True, exist_ok=True)

    for city in cities:
        params = {
            "latitude": city["lat"],
            "longitude": city["lon"],
            "hourly": HOURLY_VARS,
            "past_days": 30,
            "forecast_days": 0,
            "timezone": "Europe/Belgrade",
        }

        try:
            response = httpx.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            print(f"HTTP error for {city['name']}: status {exc.response.status_code}")
            continue
        except httpx.RequestError as exc:
            print(f"Network error for {city['name']}: {type(exc).__name__}: {exc}")
            continue
        except Exception as exc:
            print(f"Unexpected error for {city['name']}: {type(exc).__name__}: {exc}")
            continue

        if is_valid_response(data):
            out = run_path / f"{city['name'].lower()}.json"
            out.write_text(json.dumps(data, indent=2), encoding="utf-8")
        else:
            print(
                f"Invalid response for {city['name']}: missing hourly data or variables"
            )


def flatten_bronze(bronze: dict[str, dict]) -> pd.DataFrame:
    frames = []

    for slug, data in bronze.items():
        frame = pd.DataFrame(data["hourly"])
        frame["city"] = slug
        frame["latitude"] = data["latitude"]
        frame["longitude"] = data["longitude"]
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def clean_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(
        columns={"time": "timestamp", "nitrogen_dioxide": "no2", "ozone": "o3"}
    )

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    for col in POLLUTANTS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    return df


def add_columns(df: pd.DataFrame, ingested_at: datetime) -> pd.DataFrame:

    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    df["ingested_at"] = ingested_at
    return df


def apply_quality_rules(df: pd.DataFrame, now: datetime) -> tuple[pd.DataFrame, dict]:
    rows_in = len(df)
    rejected = {city: {reason: 0 for reason in REASONS} for city in df["city"].unique()}

    bad = df.duplicated(subset=["city", "timestamp"], keep="first")
    df = _reject(df, bad, "DUPLICATE", rejected)

    bad = df["pm2_5"].isna() & df["pm10"].isna()
    df = _reject(df, bad, "MISSING_VALUES", rejected)

    bad = (df[POLLUTANTS] < 0).any(axis=1)
    df = _reject(df, bad, "NEGATIVE_VALUE", rejected)

    bad = (df["pm2_5"] > MAX_PM2_5) | (df["pm10"] > MAX_PM10)
    df = _reject(df, bad, "OUT_OF_RANGE", rejected)

    bad = df["timestamp"] > now
    df = _reject(df, bad, "FUTURE_TIMESTAMP", rejected)

    rows_out = len(df)
    rejected_total = sum(sum(reason.values()) for reason in rejected.values())
    assert rows_in - rejected_total == rows_out

    report = {
        "rows_in": rows_in,
        "rows_out": rows_out,
        "rejected_total": rejected_total,
        "rejected": rejected,
    }

    return (df, report)


def write_silver(df: pd.DataFrame, report: dict, silver_root: Path) -> None:
    silver_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(silver_root / "air_quality_hourly.csv", index=False)

    with open(silver_root / "quality_report.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)


def classify_aqi(aqi: float) -> str:
    if pd.isna(aqi):
        return "Unknown"
    elif aqi > 100:
        return "Extremely poor"
    elif aqi > 80:
        return "Very poor"
    elif aqi > 60:
        return "Poor"
    elif aqi > 40:
        return "Moderate"
    elif aqi > 20:
        return "Fair"
    else:
        return "Good"


def build_gold(silver: pd.DataFrame) -> pd.DataFrame:
    gold = (
        silver.groupby(["city", "date"], as_index=False)
        .agg(
            avg_pm2_5=("pm2_5", "mean"),
            max_pm2_5=("pm2_5", "max"),
            avg_pm10=("pm10", "mean"),
            max_pm10=("pm10", "max"),
            avg_no2=("no2", "mean"),
            avg_o3=("o3", "mean"),
            avg_european_aqi=("european_aqi", "mean"),
            max_european_aqi=("european_aqi", "max"),
            hours_count=("timestamp", "count"),
        )
        .round(1)
    )

    gold["is_complete"] = gold["hours_count"] >= MINIMUM_HOURS
    gold["aqi_category"] = gold["avg_european_aqi"].apply(classify_aqi)

    return gold


def main() -> None:
    run_at = datetime.now(ZoneInfo("Europe/Belgrade")).replace(
        tzinfo=None, microsecond=0
    )

    bronze_root = Path("data") / "bronze"

    extract_to_bronze(bronze_root)
    bronze = read_latest_bronze(bronze_root)

    df = flatten_bronze(bronze)
    df = clean_types(df)
    df = add_columns(df, run_at)

    silver_root = Path("data") / "silver"
    df, report = apply_quality_rules(df, run_at)
    write_silver(df, report, silver_root)

    print(df.describe())
    # print(df.shape)
    # print(df["city"].value_counts())
    # print(df.head())
    # print(df.index.is_unique)
