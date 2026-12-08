"""Extract the operational NDFD 5-km CONUS temperature forecast at CMI.

The WMO archive bundles three-hourly forecasts. Match the station's actual
observation instants by linear interpolation between *forecast* valid times.
Cache the point series and WMO key instead of hundreds of continental grids.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from io import BytesIO
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import rasterio
from rasterio.io import MemoryFile
from rasterio.warp import transform
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "input/raw/nws"
PRODUCT = "YEUZ88_KWBN_"
BUCKET = "https://noaa-ndfd-pds.s3.amazonaws.com/"
LOCAL = ZoneInfo("America/Chicago")
UTC = timezone.utc


def client():
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=0.8, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def bulletin_keys(session, cutoff):
    for offset in (0, 1):
        day = cutoff.date() - timedelta(days=offset)
        prefix = f"wmo/temp/{day:%Y/%m/%d}/{PRODUCT}{day:%Y%m%d}"
        reply = session.get(BUCKET, params={"list-type": "2", "prefix": prefix}, timeout=35)
        reply.raise_for_status()
        root = ET.fromstring(reply.content)
        for key in sorted((n.text for n in root.findall("{*}Contents/{*}Key")), reverse=True):
            stamp = datetime.strptime(key.split("_")[-1], "%Y%m%d%H%M").replace(tzinfo=UTC)
            if stamp <= cutoff and cutoff - stamp <= timedelta(hours=18):
                yield key, stamp


def complete_messages(data):
    selected = BytesIO()
    start = data.find(b"GRIB")
    while start >= 0 and start + 16 <= len(data):
        size = int.from_bytes(data[start + 8:start + 16], "big")
        end = start + size
        if size < 20 or end > len(data) or data[end-4:end] != b"7777":
            break
        selected.write(data[start:end])
        start = data.find(b"GRIB", end)
    return selected.getvalue()


def decode(content, cutoff, begin, end):
    times, values = [], []
    messages = complete_messages(content)
    if not messages:
        return None
    with rasterio.Env(GDAL_CACHEMAX=32000000, GRIB_NORMALIZE_UNITS="YES"):
        with MemoryFile(messages) as memory, memory.open() as dataset:
            x, y = transform("EPSG:4326", dataset.crs, [-88.27550], [40.03240])
            row, col = dataset.index(x[0], y[0])
            for idx in dataset.indexes:
                meta = dataset.tags(idx)
                if (meta.get("GRIB_ELEMENT") != "T" or meta.get("GRIB_SHORT_NAME") != "2-HTGL"
                        or meta.get("GRIB_UNIT") != "[C]"):
                    continue
                ref = int(meta["GRIB_REF_TIME"].split()[0])
                valid = int(meta["GRIB_VALID_TIME"].split()[0])
                if ref > cutoff.timestamp() or not begin-10800 <= valid <= end+10800:
                    continue
                value = float(dataset.read(idx, window=((row, row+1), (col, col+1)))[0, 0])
                if np.isfinite(value) and -75 < value < 65:
                    times.append(valid)
                    values.append(round(value, 4))
    if not times or min(times) > begin or max(times) < end:
        return None
    if max(np.diff(sorted(times)), default=0) > 10800:
        return None
    return sorted(zip(times, values))


def fetch_day(day):
    path = CACHE / "point" / f"{day}.json"
    if path.exists():
        return True
    cutoff = datetime.combine(day-timedelta(days=1), time(20), LOCAL).astimezone(UTC)
    begin = int(datetime.combine(day, time(), LOCAL).timestamp())
    end = int(datetime.combine(day+timedelta(days=1), time(), LOCAL).timestamp())
    with client() as session:
        for key, issue in bulletin_keys(session, cutoff):
            # Short range covers the needed 28 forecast hours in most files.
            for headers in ({"Range": "bytes=0-3499999"}, {}):
                res = session.get(BUCKET + key, headers=headers, timeout=(12, 65))
                res.raise_for_status()
                points = decode(res.content, cutoff, begin, end)
                if points:
                    record = dict(target_date=str(day), issue_time=issue.isoformat(),
                                  key=key, grid="NDFD CONUS 5 km", unit="degC", points=points)
                    temporary = path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(record), encoding="utf-8")
                    temporary.replace(path)
                    return True
                if res.status_code == 200:
                    break
    return False


def aggregate():
    station = pd.read_csv(ROOT / "input/processed/hourly_temperature.csv")
    station["second"] = pd.to_datetime(station.valid_utc, utc=True).astype("int64") // 10**9
    daily = []
    for day, group in station.dropna(subset=["temp_f"]).groupby("target_date"):
        path = CACHE / "point" / f"{day}.json"
        if not path.exists():
            continue
        point = json.loads(path.read_text(encoding="utf-8"))
        # Rasterio normalizes GRIB temperatures to Celsius. Convert the reference
        # at ingestion so interpolation, daily means and evaluation use Fahrenheit.
        if point.get("unit", "degC") != "degC":
            raise ValueError(f"Unexpected NDFD point units in {path.name}")
        stamps, temp_c = np.array(point["points"]).T
        temp_f = temp_c * 9 / 5 + 32
        if min(group.second) < stamps[0] or max(group.second) > stamps[-1]:
            continue
        daily.append(dict(target_date=day, issue_time=point["issue_time"],
                          nws_temp_f=np.interp(group.second, stamps, temp_f).mean(),
                          valid_hours=len(group), aws_key=point["key"]))
    table = pd.DataFrame(daily, columns=["target_date", "issue_time", "nws_temp_f", "valid_hours", "aws_key"])
    table.to_csv(ROOT / "input/processed/nws_daily.csv", index=False)
    print(f"NDFD matched to observed hours on {len(table)} dates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2025, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 11, 29))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    if not args.aggregate_only:
        (CACHE / "point").mkdir(parents=True, exist_ok=True)
        days = [args.start+timedelta(days=n) for n in range((args.end-args.start).days+1)]
        def checked(day):
            try:
                return fetch_day(day)
            except (requests.RequestException, ValueError, OSError) as exc:
                print(f"{day} unavailable: {exc}", flush=True)
                return False
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            matched = 0
            for count, ok in enumerate(pool.map(checked, days), start=1):
                matched += ok
                if count % 25 == 0 or count == len(days):
                    print(f"{count}/{len(days)} dates examined, {matched} archived", flush=True)
    if not args.fetch_only:
        aggregate()


if __name__ == "__main__":
    main()
