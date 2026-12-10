"""Download real Open-Meteo ERA5 data; cache with provenance and SHA-256 verification."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from config import DATA, CITIES, VARIABLES, UNITS, ARCHIVE_URL, FORECAST_URL, SOURCE, CURRENT_SOURCE
from preprocessing import prepare, quality_report


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def request_json(url, params):
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    try:
        response = session.get(url, params=params, timeout=(10, 90))
        response.raise_for_status()
        payload = response.json()
        if payload.get("error"):
            raise ValueError(payload.get("reason", "API returned an error"))
        return payload, response.url
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(f"Weather download failed; no synthetic fallback was used: {exc}") from exc
    finally:
        session.close()


def parse_hourly(payload, location):
    declared = {v: payload["hourly_units"].get(k) for k, v in VARIABLES.items()}
    if declared != UNITS:
        raise ValueError(f"Unexpected API units: {declared}")
    frame = pd.DataFrame(payload["hourly"]).rename(columns={"time": "timestamp", **VARIABLES})
    frame["location"] = location
    return prepare(frame, declared)


def load_verified(path=None):
    path = Path(path or DATA / "historical_weather.csv")
    meta = json.loads(path.with_suffix(".metadata.json").read_text())
    if sha256(path) != meta["sha256"]:
        raise ValueError(f"Cache checksum mismatch: {path}. Restore or explicitly re-download it.")
    frame = prepare(pd.read_csv(path), meta["units"])
    if len(frame) != meta["records"]:
        raise ValueError("Cached record count differs from provenance.")
    return frame, meta


def download(cities, years, force=False):
    DATA.mkdir(exist_ok=True)
    frames, entries = [], []
    for city in cities:
        for year in years:
            path = DATA / f"{city.lower().replace(' ', '_')}_{year}.csv"
            if path.exists() and not force:
                frame, meta = load_verified(path)
                print(f"Verified cache: {city} {year}: {len(frame):,} records", flush=True)
            else:
                lat, lon = CITIES[city]
                params = dict(latitude=lat, longitude=lon, start_date=f"{year}-01-01", end_date=f"{year}-12-31",
                              hourly=",".join(VARIABLES), timezone="UTC", models="era5", temperature_unit="celsius")
                payload, url = request_json(ARCHIVE_URL, params)
                frame = parse_hourly(payload, city)
                expected = pd.date_range(f"{year}-01-01", f"{year+1}-01-01", inclusive="left", freq="h", tz="UTC")
                if not pd.DatetimeIndex(frame.timestamp).equals(expected):
                    raise ValueError("Downloaded timestamps do not cover the complete requested year.")
                report = quality_report(frame)
                if any(report["missing"].values()) or any(report["invalid"].values()):
                    raise ValueError(f"Downloaded data failed validation: {report}")
                frame.to_csv(path, index=False)
                meta = dict(source=SOURCE, source_url=url, documentation="https://open-meteo.com/en/docs/historical-weather-api",
                            location=city, requested_coordinates=[lat, lon],
                            returned_coordinates=[payload["latitude"], payload["longitude"]], elevation=payload.get("elevation"),
                            start=str(frame.timestamp.min()), end=str(frame.timestamp.max()), records=len(frame),
                            units=UNITS, model="era5", timezone="UTC", quality=report,
                            downloaded_at=datetime.now(timezone.utc).isoformat(), sha256=sha256(path))
                path.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2))
                print(f"Downloaded: {city} {year}: {len(frame):,} authentic reanalysis records", flush=True)
            frames.append(frame)
            entries.append(meta)
    combined = prepare(pd.concat(frames, ignore_index=True))
    target = DATA / "historical_weather.csv"
    combined.to_csv(target, index=False)
    meta = dict(source=SOURCE, records=len(combined), units=UNITS, timezone="UTC", sources=entries,
                sha256=sha256(target), quality=quality_report(combined))
    target.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2))
    return combined, meta


def fetch_current(location, lat, lon):
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Latitude/longitude are outside valid ranges.")
    params = dict(latitude=lat, longitude=lon, current=",".join(VARIABLES), hourly=",".join(VARIABLES),
                  past_days=4, forecast_days=1, timezone="UTC", temperature_unit="celsius")
    payload, url = request_json(FORECAST_URL, params)
    hourly = parse_hourly(payload, location)
    current = payload["current"]
    units = {v: payload["current_units"].get(k) for k, v in VARIABLES.items()}
    if units != UNITS:
        raise ValueError("Current weather units do not match the model contract.")
    timestamp = pd.to_datetime(current["time"], utc=True)
    # Keep only earlier hourly estimates, then append the actual API current record.
    # An exact hour is replaced; a quarter-hour reading follows its earlier hourly context.
    context = hourly[hourly.timestamp < timestamp]
    row = {v: current[k] for k, v in VARIABLES.items()}
    row.update(timestamp=timestamp, location=location)
    frame = prepare(pd.concat([context, pd.DataFrame([row])], ignore_index=True), units)
    meta = dict(source=CURRENT_SOURCE, source_url=url, timestamp=str(timestamp),
                retrieved_at=datetime.now(timezone.utc).isoformat(), units=units,
                requested_coordinates=[lat, lon], returned_coordinates=[payload["latitude"], payload["longitude"]],
                records=len(frame), stale=False)
    return frame, meta


def current_with_cache(location, lat, lon, cache_dir=DATA):
    """Only verified previous downloads can replace a failed live request; visibly stale."""
    cache_dir.mkdir(exist_ok=True)
    key = hashlib.sha256(f"{location}:{lat:.5f}:{lon:.5f}".encode()).hexdigest()[:16]
    path = cache_dir / f"current_{key}.csv"
    try:
        frame, meta = fetch_current(location, lat, lon)
        frame.to_csv(path, index=False)
        meta["sha256"] = sha256(path)
        path.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2))
        return frame, meta
    except (RuntimeError, ValueError, KeyError) as exc:
        if not path.exists():
            raise RuntimeError(f"{exc} No verified current cache; use offline Historical replay.") from exc
        frame, meta = load_verified(path)
        meta.update(stale=True, fetch_error=str(exc))
        return frame, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cities", nargs="+", choices=list(CITIES), default=list(CITIES))
    parser.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025])
    parser.add_argument("--force", action="store_true", help="Explicitly replace downloaded year caches")
    parser.add_argument("--current", choices=list(CITIES), help="Fetch current estimates plus past-only context and verify the cache")
    args = parser.parse_args()
    try:
        if args.current:
            frame, meta = current_with_cache(args.current, *CITIES[args.current])
            print(json.dumps(meta, indent=2))
            print(frame.tail(2).to_string(index=False))
        else:
            frame, _ = download(args.cities, args.years, args.force)
            print(f"Saved {len(frame):,} records to {DATA / 'historical_weather.csv'}")
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc))
