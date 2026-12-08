"""Download CMI observations, derive local-day targets and 19:45-as-of features."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "input" / "raw" / "iem"
PROCESSED = ROOT / "input" / "processed"
ZONE = "America/Chicago"
WEATHER = ("dry", "rainy", "snowy")
ENDPOINT = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
FIELDS = ("tmpf", "dwpf", "relh", "mslp", "p01i", "drct", "sknt",
          "skyc1", "skyc2", "skyc3", "skyc4", "wxcodes", "metar")
START = pd.Timestamp("2005-12-23", tz=ZONE).tz_convert("UTC")


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(data)
        temporary_path = handle.name
    os.replace(temporary_path, path)


def iso_utc(stamp):
    return stamp.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def download_slice(start, end, report_type, prefix):
    """Return a validated and compressed CSV, caching exact UTC request bounds."""
    label = {3: "routine", 4: "special"}[report_type]
    path = RAW / f"{prefix}_{label}.csv.gz"
    meta = path.with_suffix(".json")
    params = dict(network="IL_ASOS", station="CMI", data=",".join(FIELDS),
                  sts=iso_utc(start), ets=iso_utc(end), tz="UTC", format="onlycomma",
                  report_type=report_type, trace="0.0001", missing="M")
    url = ENDPOINT + "?" + urlencode(params)
    if meta.is_file() and path.is_file():
        old = json.loads(meta.read_text(encoding="utf-8"))
        if old.get("url") == url and old.get("sha256_gzip") == hashlib.sha256(path.read_bytes()).hexdigest():
            return path
    for attempt in range(4):
        try:
            request = Request(url, headers={"User-Agent": "CS441-CMI-station-study/1.0"})
            with urlopen(request, timeout=150) as response:
                data = response.read()
            header = data.split(b"\n", 1)[0].strip().decode("utf-8-sig").split(",")
            if header != ["station", "valid", *FIELDS]:
                raise ValueError(f"Unexpected IEM response for {start} {label}: {data[:160]!r}")
            rows = max(0, len(data.rstrip().splitlines()) - 1)
            if report_type == 3 and end - start > pd.Timedelta(days=1) and rows == 0:
                raise ValueError(f"Empty routine archive for {start} through {end}")
            compressed = gzip.compress(data, mtime=0)
            atomic_bytes(path, compressed)
            manifest = dict(url=url, rows=rows, fetched_at=iso_utc(pd.Timestamp.now(tz="UTC")),
                            start=iso_utc(start), end_exclusive=iso_utc(end),
                            sha256_gzip=hashlib.sha256(compressed).hexdigest())
            atomic_bytes(meta, json.dumps(manifest, indent=2).encode("utf-8"))
            print(f"Downloaded {path.name}: {rows:,} observations", flush=True)
            time.sleep(1.1)
            return path
        except (OSError, ValueError) as exc:
            if attempt == 3:
                raise RuntimeError(f"Could not download IEM {start}..{end}, {label}") from exc
            time.sleep(min(2**(attempt+1), 10))


def fetch(as_of, recent=False):
    # Round to the minute so the archive's exclusive end is unambiguous.
    end = as_of.floor("min")
    if recent:
        start = (end.tz_convert(ZONE).normalize() - pd.DateOffset(days=16)).tz_convert("UTC")
        spans = [(start, end, "recent")]
    else:
        spans = []
        start = START
        while start < end:
            stop = min(end, pd.Timestamp(f"{start.year + 1}-01-01", tz="UTC"))
            spans.append((start, stop, str(start.year)))
            start = stop
    return {kind: [download_slice(a, b, kind, name) for a, b, name in spans] for kind in (3, 4)}


WX_TOKEN = re.compile(r"^[+-]?(?:SH|TS|FZ)?((?:DZ|RA|SN|SG|IC|PL|GR|GS|UP){1,3})$")
TIMED_METAR = re.compile(r"\bKCMI\s+(?:COR\s+)?\d{6}Z\b")
SKY_CLEAR = {"SKC", "CLR", "FEW", "SCT"}
SKY_CLOUDY = {"BKN", "OVC"}


def weather_evidence(wx, raw):
    """Snow, rain, ambiguous precipitation, and usable present-weather sensor evidence."""
    raw = str(raw).upper()
    body = raw.split(" RMK ", 1)[0]
    body = re.split(r"\s(?:TEMPO|BECMG|NOSIG)\b", body, maxsplit=1)[0]
    usable = bool(TIMED_METAR.search(body)) and not re.search(r"\b(?:PWINO|NIL)\b", raw)
    # Use the station observation group, never nearby weather or past events in remarks.
    tokens = body.split() if TIMED_METAR.search(body) else str(wx).split()
    types = set()
    for token in tokens:
        match = WX_TOKEN.fullmatch(token.strip("="))
        if match:
            types.update(re.findall("..", match.group(1)))
    return (bool(types & {"SN", "SG"}), bool(types & {"RA", "DZ"}),
            bool(types & {"UP", "PL", "IC", "GR", "GS"}), bool(usable))


def read_reports(paths):
    frames = [pd.read_csv(path, dtype=str, keep_default_na=False) for path in paths]
    frame = pd.concat(frames, ignore_index=True)
    if set(frame["station"].unique()) - {"CMI"}:
        raise ValueError("Unexpected station in IEM archive")
    frame["valid_utc"] = pd.to_datetime(frame["valid"], utc=True, errors="raise")
    # At duplicate timestamps rank usable, more complete, corrected reports first.
    frame["_available"] = (~frame[list(FIELDS)].isin(["", "M"])).sum(axis=1)
    frame["_cor"] = frame["metar"].str.contains(r"\bCOR\b", regex=True)
    frame = frame.sort_values(["valid_utc", "_cor", "_available", "metar"])
    return frame.drop_duplicates("valid_utc", keep="last").reset_index(drop=True)


def add_fields(frame):
    frame = frame.copy()
    utc = pd.DatetimeIndex(frame["valid_utc"])
    local = utc.tz_convert(ZONE)
    frame["date"] = local.tz_localize(None).normalize()
    frame["hour_utc"] = utc.floor("h")
    frame["hour"] = local.hour
    frame["minute_of_day"] = local.hour * 60 + local.minute
    frame["minute_distance"] = np.abs(local.minute - 53)
    if len(frame):
        evidence = [weather_evidence(wx, raw) for wx, raw in zip(frame["wxcodes"], frame["metar"])]
        frame[["snow", "rain", "other_precip", "wx_usable"]] = pd.DataFrame(evidence, index=frame.index)
    else:
        for name in ("snow", "rain", "other_precip", "wx_usable"):
            frame[name] = False
    for name in ("tmpf", "dwpf", "relh", "mslp", "p01i", "drct", "sknt"):
        frame[name] = pd.to_numeric(frame[name].replace("T", "0.0001"), errors="coerce")
    # IEM supplies air temperature and dew point in degrees Fahrenheit.
    frame["temp_f"] = frame["tmpf"].where(frame["tmpf"].between(-80, 145))
    frame["dew_f"] = frame["dwpf"].where(frame["dwpf"].between(-90, 110))
    frame["rh"] = frame["relh"].where(frame["relh"].between(0, 100))
    frame["pressure"] = frame["mslp"].where(frame["mslp"].between(870, 1090))
    precip = frame["p01i"].where(frame["p01i"].ge(0))
    frame["trace"] = precip.eq(0.0001).astype(float).where(precip.notna())
    frame["precip_mm"] = precip.mask(precip.eq(0.0001), 0) * 25.4
    frame["wet_gauge"] = precip.gt(0)
    frame["wind"] = frame["sknt"].where(frame["sknt"].between(0, 200)) * 0.514444
    angle = np.deg2rad(frame["drct"].where(frame["drct"].between(0, 360)))
    frame["wind_u"] = (-frame["wind"] * np.sin(angle)).mask(frame["wind"].eq(0), 0)
    frame["wind_v"] = (-frame["wind"] * np.cos(angle)).mask(frame["wind"].eq(0), 0)
    layers = frame[["skyc1", "skyc2", "skyc3", "skyc4"]]
    cloud = layers.isin(SKY_CLOUDY).any(axis=1)
    clear = layers.isin(SKY_CLEAR).any(axis=1)
    frame["cloud"] = cloud.astype(float).where((cloud | clear) & ~layers.isin(["VV"]).any(axis=1))
    return frame


def hourly_reports(frame):
    # CMI ordinarily reports at :53. A UTC bin keeps both fall-back hours.
    ranked = frame.sort_values(["hour_utc", "minute_distance", "valid_utc"],
                               ascending=[True, True, False])
    return ranked.drop_duplicates("hour_utc").sort_values("valid_utc")


def aggregate(frame):
    group = frame.groupby("date")
    result = group.agg(temp_mean=("temp_f", "mean"), temp_min=("temp_f", "min"),
                       temp_max=("temp_f", "max"), rh_mean=("rh", "mean"),
                       dew_mean=("dew_f", "mean"), pressure_mean=("pressure", "mean"),
                       wind_mean=("wind", "mean"), wind_u_mean=("wind_u", "mean"),
                       wind_v_mean=("wind_v", "mean"), cloudy_fraction=("cloud", "mean"),
                       temp_hours=("temp_f", "count"), precip_hours=("precip_mm", "count"),
                       cloud_hours=("cloud", "count"))
    result["precip_mm"] = group["precip_mm"].sum(min_count=1)
    result["trace_hours"] = group["trace"].sum(min_count=1)
    return result


def complete_targets(routine, specials, slots, dates, as_of):
    daily = pd.DataFrame(index=dates)
    local_start = dates.tz_localize(ZONE)
    next_start = (dates + pd.Timedelta(days=1)).tz_localize(ZONE)
    daily["expected_hours"] = ((next_start - local_start) / pd.Timedelta(hours=1)).astype(int)
    daily["temp_hours"] = slots.groupby("date")["temp_f"].count().reindex(dates, fill_value=0)
    valid_temp = slots.loc[slots.temp_f.notna()].copy()
    valid_temp["quarter"] = valid_temp.hour // 6
    quarter_count = valid_temp.groupby("date")["quarter"].nunique().reindex(dates, fill_value=0)
    temp_ok = (daily.temp_hours >= np.ceil(.75 * daily.expected_hours)) & (quarter_count == 4)
    daily["temp_f"] = valid_temp.groupby("date").temp_f.mean().where(temp_ok)
    daily["temp_reason"] = np.where(temp_ok, "ok", "insufficient_hourly_temperature")
    events = pd.concat([routine[["date", "snow", "rain", "other_precip", "wet_gauge"]],
                        specials[["date", "snow", "rain", "other_precip", "wet_gauge"]]])
    signals = events.groupby("date").any().reindex(dates, fill_value=False)
    wx_hours = slots.groupby("date").wx_usable.sum().reindex(dates, fill_value=0)
    daily["weather_hours"] = wx_hours
    day_sky = slots.loc[slots.hour.between(8, 15)].groupby("date").cloud.agg(["mean", "count"])
    daily["daylight_cloud_hours"] = day_sky["count"].reindex(dates, fill_value=0)
    day_cloud = day_sky["mean"].reindex(dates)
    unknown_phase = signals.other_precip | signals.wet_gauge
    conditions = [signals.snow, signals.rain, unknown_phase,
                  wx_hours < np.ceil(.75 * daily.expected_hours), daily.daylight_cloud_hours < 6]
    daily["weather"] = np.select(conditions, ["snowy", "rainy", "", "", ""], default="dry")
    daily["weather_reason"] = np.select(
        [*conditions, day_cloud >= .5], ["observed_snow", "observed_rain", "unresolved_precipitation",
                                        "insufficient_present_weather", "insufficient_daylight_sky", "dry_cloudy"],
        default="dry_clear")
    open_day = next_start > as_of
    daily.loc[open_day, ["temp_reason", "weather_reason"]] = "day_in_progress"
    daily.loc[open_day, "temp_f"] = np.nan
    daily.loc[open_day, "weather"] = ""
    daily.index.name = "target_date"
    return daily


def build_tables(routine, specials, as_of):
    routine = add_fields(routine.loc[routine.valid_utc < as_of].copy())
    specials = add_fields(specials.loc[specials.valid_utc < as_of].copy())
    if routine.empty:
        raise ValueError("No routine CMI reports in preparation window")
    dates = pd.date_range(routine.date.min(), as_of.tz_convert(ZONE).tz_localize(None).normalize())
    full = hourly_reports(routine)
    actuals = complete_targets(routine, specials, full, dates, as_of)
    history = aggregate(full).reindex(dates)
    history["temp_mean"] = actuals["temp_f"]
    # Select eligible observations BEFORE choosing a representative for a cutoff hour.
    early = hourly_reports(routine.loc[routine.minute_of_day <= 19 * 60 + 45])
    partial = aggregate(early).reindex(dates).add_suffix("_to_cutoff")
    latest = early.groupby("date").tail(1).set_index("date")
    last_obs = latest.valid_utc.reindex(dates)
    instant = latest[["temp_f", "rh", "dew_f", "pressure", "wind_u", "wind_v", "cloud"]].reindex(dates)
    slots = [partial, instant.add_suffix("_latest"), instant[["temp_f", "pressure", "rh"]].diff().add_suffix("_change_1d")]
    slots.extend(history.shift(lag).add_suffix(f"_lag{lag}") for lag in range(1, 8))
    features = pd.concat(slots, axis=1)
    features["last_observation_utc"] = last_obs.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    issue = (dates + pd.Timedelta(hours=20)).tz_localize(ZONE)
    age = (pd.Series(issue.tz_convert("UTC"), index=dates) - last_obs) / pd.Timedelta(hours=1)
    features = features.loc[(dates >= dates[0] + pd.Timedelta(days=7)) & (issue <= as_of)
                            & age.between(0, 4) & history["temp_mean"].shift(1).rolling(7, min_periods=1).count().ge(4)]
    features.index.name = "issue_date"
    hourly = full.loc[full.temp_f.notna(), ["valid_utc", "date", "temp_f"]].rename(columns={"date": "target_date"})
    hourly["valid_utc"] = hourly.valid_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return features, actuals, hourly


def quality_summary(actuals):
    rows = []
    for year, sub in actuals.groupby(actuals.index.year):
        counts = sub.weather.value_counts()
        rows.append(dict(year=year, calendar_days=len(sub), expected_hours=int(sub.expected_hours.sum()),
                         temperature_observed_hours=int(sub.temp_hours.sum()),
                         usable_weather_hours=int(sub.weather_hours.sum()),
                         complete_temp_days=int(sub.temp_f.notna().sum()),
                         unknown_weather_days=int(sub.weather.isna().sum() + counts.get("", 0)),
                         **{f"{label}_days": int(counts.get(label, 0)) for label in WEATHER}))
    return pd.DataFrame(rows)


def save_table(table, path, key, recent=False, replace_since=None):
    if recent and path.exists():
        old = pd.read_csv(path, dtype={key: str}, keep_default_na=False)
        old = old.loc[old[key] < replace_since].copy()
        if "weather" in old:
            # Both legacy dry labels had the same coverage requirements.
            old["weather"] = old["weather"].replace({"sunny": "dry", "cloudy": "dry"})
        table = pd.concat([old, table], ignore_index=True)
    # Text CSV is easy to inspect without optional binary-format dependencies.
    atomic_bytes(path, table.to_csv(index=False, float_format="%.6f", date_format="%Y-%m-%d").encode("utf-8"))
    return table


def prepare(as_of=None, recent=False, cached=False):
    as_of = pd.Timestamp.now(tz="UTC") if as_of is None else pd.to_datetime(as_of, utc=True)
    if recent:
        # A legacy Celsius cache needs a complete replay from the original IEM observations.
        for name, legacy in (("features", "temp_c_latest"), ("actuals", "temp_c"), ("hourly_temperature", "temp_c")):
            path = PROCESSED / f"{name}.csv"
            if path.exists() and legacy in pd.read_csv(path, nrows=0).columns:
                print("Rebuilding the historical tables from raw Fahrenheit observations.")
                recent = False
                break
    if cached:
        paths = {kind: sorted(RAW.glob(f"[0-9][0-9][0-9][0-9]_{tag}.csv.gz"))
                 for kind, tag in ((3, "routine"), (4, "special"))}
        if not all(paths.values()):
            raise ValueError("Both routine and special yearly archives are required for --cached")
        # A local replay can only cover the common end of the retrieved archives.
        archive_end = min(pd.Timestamp(json.loads(files[-1].with_suffix(".json").read_text())["end_exclusive"])
                          for files in paths.values())
        as_of = min(as_of, archive_end)
    else:
        paths = fetch(as_of, recent)
    routine = read_reports(paths[3])
    special = read_reports(paths[4])
    features, actuals, hourly = build_tables(routine, special, as_of)
    local_today = as_of.tz_convert(ZONE).tz_localize(None).normalize()
    start = local_today - pd.Timedelta(days=7) if recent else pd.Timestamp("2005-12-23")
    for name, key, frame in (("features", "issue_date", features), ("actuals", "target_date", actuals)):
        frame = frame.loc[frame.index >= start].reset_index()
        frame[key] = frame[key].dt.strftime("%Y-%m-%d")
        combined = save_table(frame, PROCESSED / f"{name}.csv", key, recent, start.strftime("%Y-%m-%d"))
        if name == "actuals":
            summarized = combined.copy()
            summarized.index = pd.to_datetime(summarized.pop(key))
            for col in ("expected_hours", "temp_hours", "weather_hours", "temp_f"):
                summarized[col] = pd.to_numeric(summarized[col], errors="coerce")
            save_table(quality_summary(summarized), PROCESSED / "quality.csv", "year")
    hourly = hourly.loc[hourly.target_date >= start]
    save_table(hourly, PROCESSED / "hourly_temperature.csv", "valid_utc", recent,
               iso_utc(start.tz_localize(ZONE).tz_convert("UTC")))
    print(f"Prepared {len(features):,} issue rows, {len(actuals):,} target days. As-of {iso_utc(as_of)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--recent", action="store_true", help="Fetch a short warm-up and refresh the last seven days")
    mode.add_argument("--cached", action="store_true", help="Rebuild from the local yearly source snapshot")
    parser.add_argument("--as-of", help="ISO UTC cutoff, defaults to the current instant")
    opts = parser.parse_args()
    prepare(opts.as_of, opts.recent, opts.cached)
