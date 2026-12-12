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

ROOT = Path(__file__).resolve().parent
RAW, PROCESSED = ROOT / "input/raw/iem", ROOT / "input/processed"
ZONE = "America/Chicago"
WEATHER = ("dry", "rainy", "snowy")
ENDPOINT = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
FIELDS = (
    "tmpf", "dwpf", "relh", "mslp", "p01i", "drct", "sknt",
    "skyc1", "skyc2", "skyc3", "skyc4", "wxcodes", "metar",
)
REPORTS = {3: "routine", 4: "special"}
START = pd.Timestamp("2005-12-23", tz=ZONE).tz_convert("UTC")
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
WX_TOKEN = re.compile(r"[+-]?(?:SH|TS|FZ)?((?:DZ|RA|SN|SG|IC|PL|GR|GS|UP){1,3})")
TIMED_METAR = re.compile(r"\bKCMI\s+(?:COR\s+)?\d{6}Z\b")
SKY_CLEAR, SKY_CLOUDY = {"SKC", "CLR", "FEW", "SCT"}, {"BKN", "OVC"}


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(data)
    os.replace(handle.name, path)


def write_csv(frame, path, **format_options):
    atomic_write(path, frame.to_csv(index=False, **format_options).encode("utf-8"))


def write_json(obj, path):
    atomic_write(
        path,
        (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"),
    )


def sort_dates(frame, key):
    frame = frame.assign(**{key: pd.to_datetime(frame[key]).dt.strftime("%Y-%m-%d")})
    if frame[key].isna().any() or not frame[key].is_unique:
        raise ValueError(f"Expected exactly one row per {key}.")
    return frame.sort_values(key, ignore_index=True)


def load_tables(*, include_actuals=True, directory=PROCESSED):
    features = sort_dates(pd.read_csv(directory / "features.csv"), "issue_date")
    if not {"temp_f_latest", "dew_f_latest"}.issubset(features):
        raise ValueError("Rebuild the processed forecast features with native Fahrenheit temperatures.")
    if not include_actuals:
        return features, None

    actuals = sort_dates(pd.read_csv(directory / "actuals.csv"), "target_date")
    if "temp_f" not in actuals:
        raise ValueError("Rebuild the processed observations with native Fahrenheit temperatures.")
    actuals["weather"] = actuals.weather.replace({"sunny": "dry", "cloudy": "dry"})
    invalid = set(actuals.weather.dropna()) - set(WEATHER)
    if invalid:
        raise ValueError(f"Unrecognized weather labels: {sorted(invalid)}")
    return features, actuals


def prepare_inputs(features, lead_days, columns):
    if lead_days not in (1, 2):
        raise ValueError("lead_days must be 1 or 2.")
    data = sort_dates(features, "issue_date")
    cutoff = pd.to_datetime(data.issue_date + " 19:45").dt.tz_localize(ZONE)
    observed = pd.to_datetime(data.last_observation_utc, utc=True)
    if observed.isna().any() or observed.gt(cutoff).any():
        raise ValueError("An input row has a missing or post-cutoff observation time.")
    target = pd.to_datetime(data.issue_date) + pd.Timedelta(days=lead_days)
    phase = 2 * np.pi * (target.dt.dayofyear - 1) / np.where(target.dt.is_leap_year, 366, 365)
    dated_features = data.assign(
        target_date=target.dt.strftime("%Y-%m-%d"),
        target_season_sin=np.sin(phase),
        target_season_cos=np.cos(phase),
    )
    if missing := set(columns).difference(dated_features.columns):
        raise ValueError(f"Missing model input columns: {sorted(missing)}")
    numeric_features = dated_features[columns].apply(pd.to_numeric, errors="raise")
    numeric_features = numeric_features.replace([np.inf, -np.inf], np.nan)
    return dated_features, numeric_features


def format_utc(stamp):
    return stamp.tz_convert("UTC").strftime(UTC_FORMAT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare local-day CMI targets and 19:45 features.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--recent", action="store_true", help="Refresh the last seven days")
    mode.add_argument("--cached", action="store_true", help="Replay local yearly archives")
    parser.add_argument("--as-of", help="ISO UTC cutoff, defaults to the current instant")
    args = parser.parse_args()
    recent, cached = args.recent, args.cached
    as_of = pd.Timestamp.now(tz="UTC") if args.as_of is None else pd.to_datetime(args.as_of, utc=True)

    for name, legacy in (
        ("features", "temp_c_latest"),
        ("actuals", "temp_c"),
    ):
        path = PROCESSED / f"{name}.csv"
        if recent and path.exists() and legacy in pd.read_csv(path, nrows=0):
            print("Rebuilding the historical tables from raw Fahrenheit observations.")
            recent = False

    if cached:
        paths = {
            kind: sorted(RAW.glob(f"[0-9][0-9][0-9][0-9]_{tag}.csv.gz"))
            for kind, tag in REPORTS.items()
        }
        if not all(paths.values()):
            raise ValueError("Both routine and special yearly archives are required for --cached")
        as_of = min(
            as_of,
            *(
                pd.Timestamp(json.loads(files[-1].with_suffix(".json").read_bytes())["end_exclusive"])
                for files in paths.values()
            ),
        )
    else:
        end = as_of.tz_convert("UTC").floor("min")
        if recent:
            start = end.tz_convert(ZONE).normalize() - pd.DateOffset(days=16)
            spans = [(start.tz_convert("UTC"), end, "recent")]
        else:
            bounds = [
                START,
                *(pd.Timestamp(f"{year}-01-01", tz="UTC") for year in range(START.year + 1, end.year + 1)),
                end,
            ]
            spans = [(a, b, str(a.year)) for a, b in zip(bounds, bounds[1:]) if a < b]

        paths = {kind: [] for kind in REPORTS}
        for kind in REPORTS:
            for start, end, prefix in spans:
                path = RAW / f"{prefix}_{REPORTS[kind]}.csv.gz"
                meta = path.with_suffix(".json")
                params = dict(
                    network="IL_ASOS",
                    station="CMI",
                    data=",".join(FIELDS),
                    sts=format_utc(start),
                    ets=format_utc(end),
                    tz="UTC",
                    format="onlycomma",
                    report_type=kind,
                    trace="0.0001",
                    missing="M",
                )
                url = ENDPOINT + "?" + urlencode(params)
                if meta.is_file() and path.is_file():
                    old = json.loads(meta.read_bytes())
                    if (
                        old.get("url") == url
                        and old.get("sha256_gzip") == hashlib.sha256(path.read_bytes()).hexdigest()
                    ):
                        paths[kind].append(path)
                        continue

                for attempt in range(4):
                    try:
                        with urlopen(
                            Request(url, headers={"User-Agent": "CS441-CMI-station-study/1.0"}), timeout=150
                        ) as response:
                            data = response.read()
                        header, *rows = data.rstrip().splitlines()
                        if header.strip().decode("utf-8-sig").split(",") != ["station", "valid", *FIELDS]:
                            raise ValueError(f"Unexpected IEM response: {data[:160]!r}")
                        if kind == 3 and end - start > pd.Timedelta(days=1) and not rows:
                            raise ValueError(f"Empty routine archive for {start} through {end}")
                        compressed = gzip.compress(data, mtime=0)
                        manifest = dict(
                            url=url,
                            rows=len(rows),
                            fetched_at=format_utc(pd.Timestamp.now(tz="UTC")),
                            start=params["sts"],
                            end_exclusive=params["ets"],
                            sha256_gzip=hashlib.sha256(compressed).hexdigest(),
                        )
                        atomic_write(path, compressed)
                        atomic_write(meta, json.dumps(manifest, indent=2).encode())
                        print(f"Downloaded {path.name}: {len(rows):,} observations", flush=True)
                        time.sleep(1.1)
                        paths[kind].append(path)
                        break
                    except (OSError, ValueError) as exc:
                        if attempt == 3:
                            raise RuntimeError(
                                f"Could not download IEM {start}..{end}, {REPORTS[kind]}"
                            ) from exc
                        time.sleep(min(2**(attempt + 1), 10))

    reports_by_kind = {}
    for kind in REPORTS:
        frame = pd.concat(
            [pd.read_csv(path, dtype=str, keep_default_na=False) for path in paths[kind]],
            ignore_index=True,
        )
        if not frame.station.eq("CMI").all():
            raise ValueError("Unexpected station in IEM archive")
        frame["valid_utc"] = pd.to_datetime(frame.valid, utc=True)
        frame["_available"] = (~frame[list(FIELDS)].isin(["", "M"])).sum(axis=1)
        frame["_cor"] = frame.metar.str.contains(r"\bCOR\b")
        frame = frame.sort_values(["valid_utc", "_cor", "_available", "metar"]).drop_duplicates(
            "valid_utc", keep="last", ignore_index=True
        )
        frame = frame.loc[frame.valid_utc < as_of]

        local = frame.valid_utc.dt.tz_convert(ZONE).dt
        frame = frame.assign(
            date=local.tz_localize(None).dt.normalize(),
            hour_utc=frame.valid_utc.dt.floor("h"),
            hour=local.hour,
            minute_of_day=local.hour * 60 + local.minute,
            minute_distance=abs(local.minute - 53),
        )
        weather_evidence = []
        for wx, metar in zip(frame.wxcodes, frame.metar):
            report_text = str(metar).upper()
            body = re.split(r" RMK |\s(?:TEMPO|BECMG|NOSIG)\b", report_text, maxsplit=1)[0]
            has_timestamp = bool(TIMED_METAR.search(body))
            tokens = (body if has_timestamp else str(wx)).split()
            matches = (WX_TOKEN.fullmatch(token.strip("=")) for token in tokens)
            precipitation_types = set(re.findall("..", "".join(match[1] for match in matches if match)))
            weather_evidence.append(
                (
                    bool(precipitation_types & {"SN", "SG"}),
                    bool(precipitation_types & {"RA", "DZ"}),
                    bool(precipitation_types & {"UP", "PL", "IC", "GR", "GS"}),
                    has_timestamp and not re.search(r"\b(?:PWINO|NIL)\b", report_text),
                )
            )
        wx_columns = ["snow", "rain", "other_precip", "wx_usable"]
        frame[wx_columns] = pd.DataFrame(
            weather_evidence,
            columns=wx_columns,
            index=frame.index,
            dtype=bool,
        )
        numeric = list(FIELDS[:7])
        frame[numeric] = frame[numeric].replace("T", "0.0001").apply(pd.to_numeric, errors="coerce")
        for dest, src, low, high in (
            ("temp_f", "tmpf", -80, 145),
            ("dew_f", "dwpf", -90, 110),
            ("rh", "relh", 0, 100),
            ("pressure", "mslp", 870, 1090),
        ):
            frame[dest] = frame[src].where(frame[src].between(low, high))

        precip = frame.p01i.where(frame.p01i.ge(0))
        frame["trace"] = precip.eq(.0001).astype(float).where(precip.notna())
        frame["precip_mm"] = precip.mask(precip.eq(.0001), 0) * 25.4
        frame["wet_gauge"] = precip.gt(0)
        frame["wind"] = frame.sknt.where(frame.sknt.between(0, 200)) * .514444
        angle = np.deg2rad(frame.drct.where(frame.drct.between(0, 360)))
        for name, component in (("wind_u", np.sin), ("wind_v", np.cos)):
            frame[name] = (-frame.wind * component(angle)).mask(frame.wind.eq(0), 0)
        layers = frame[list(FIELDS[7:11])]
        cloud, clear = (layers.isin(codes).any(axis=1) for codes in (SKY_CLOUDY, SKY_CLEAR))
        frame["cloud"] = cloud.astype(float).where((cloud | clear) & ~layers.eq("VV").any(axis=1))
        reports_by_kind[kind] = frame

    routine, specials = reports_by_kind[3], reports_by_kind[4]

    if routine.empty:
        raise ValueError("No routine CMI reports in preparation window")
    dates = pd.date_range(routine.date.min(), as_of.tz_convert(ZONE).date())
    summaries = []
    for reports in (routine, routine.loc[routine.minute_of_day <= 19 * 60 + 45]):
        ranked = reports.sort_values(
            ["hour_utc", "minute_distance", "valid_utc"], ascending=[True, True, False]
        )
        hourly = ranked.drop_duplicates("hour_utc").sort_values("valid_utc")
        group = hourly.groupby("date")
        daily = group.agg(
            temp_mean=("temp_f", "mean"),
            temp_min=("temp_f", "min"),
            temp_max=("temp_f", "max"),
            rh_mean=("rh", "mean"),
            dew_mean=("dew_f", "mean"),
            pressure_mean=("pressure", "mean"),
            wind_mean=("wind", "mean"),
            wind_u_mean=("wind_u", "mean"),
            wind_v_mean=("wind_v", "mean"),
            cloudy_fraction=("cloud", "mean"),
            temp_hours=("temp_f", "count"),
            precip_hours=("precip_mm", "count"),
            cloud_hours=("cloud", "count"),
        )
        daily = daily.join(
            group[["precip_mm", "trace"]].sum(min_count=1).rename(columns={"trace": "trace_hours"})
        )
        summaries.append((hourly, daily))
    (full, full_daily), (early, early_daily) = summaries

    next_day = (dates + pd.Timedelta(days=1)).tz_localize(ZONE)
    actuals = pd.DataFrame(
        {"expected_hours": (next_day - dates.tz_localize(ZONE)).total_seconds().astype(int) // 3600},
        index=dates,
    )
    hourly = full.dropna(subset=["temp_f"])
    actuals["temp_hours"] = hourly.groupby("date").size().reindex(dates, fill_value=0)
    quarters = (hourly.hour // 6).groupby(hourly.date).nunique().reindex(dates, fill_value=0)
    minimum = .75 * actuals.expected_hours
    temp_ok = (actuals.temp_hours >= minimum) & quarters.eq(4)
    actuals["temp_f"] = hourly.groupby("date").temp_f.mean().where(temp_ok)
    actuals["temp_reason"] = np.where(temp_ok, "ok", "insufficient_hourly_temperature")

    columns = ["date", "snow", "rain", "other_precip", "wet_gauge"]
    signals = (
        pd.concat([routine[columns], specials[columns]])
        .groupby("date")
        .any()
        .reindex(dates, fill_value=False)
    )
    actuals["weather_hours"] = full.groupby("date").wx_usable.sum().reindex(dates, fill_value=0)
    sky = full.loc[full.hour.between(8, 15)].groupby("date").cloud.agg(["mean", "count"]).reindex(dates)
    actuals["daylight_cloud_hours"] = sky["count"].fillna(0).astype(int)
    reasons = [
        signals.snow,
        signals.rain,
        signals.other_precip | signals.wet_gauge,
        actuals.weather_hours < minimum,
        actuals.daylight_cloud_hours < 6,
        sky["mean"].ge(.5),
    ]
    reason = np.select(reasons, range(len(reasons)), default=len(reasons))
    actuals["weather"] = np.choose(reason, ["snowy", "rainy", "", "", "", "dry", "dry"])
    actuals["weather_reason"] = np.choose(
        reason,
        [
            "observed_snow",
            "observed_rain",
            "unresolved_precipitation",
            "insufficient_present_weather",
            "insufficient_daylight_sky",
            "dry_cloudy",
            "dry_clear",
        ],
    )
    actuals.loc[next_day > as_of, ["temp_f", "temp_reason", "weather", "weather_reason"]] = [
        np.nan, "day_in_progress", "", "day_in_progress",
    ]
    actuals = actuals.rename_axis("target_date")
    history = full_daily.reindex(dates).assign(temp_mean=actuals.temp_f)

    latest = early.drop_duplicates("date", keep="last").set_index("date").reindex(dates)
    instant = latest[["temp_f", "rh", "dew_f", "pressure", "wind_u", "wind_v", "cloud"]]
    parts = [
        early_daily.reindex(dates).add_suffix("_to_cutoff"),
        instant.add_suffix("_latest"),
        instant[["temp_f", "pressure", "rh"]].diff().add_suffix("_change_1d"),
    ]
    parts.extend(history.shift(lag).add_suffix(f"_lag{lag}") for lag in range(1, 8))
    features = pd.concat(parts, axis=1).assign(last_observation_utc=latest.valid_utc.dt.strftime(UTC_FORMAT))
    issue = (dates + pd.Timedelta(hours=20)).tz_localize(ZONE)
    age = (issue.tz_convert("UTC") - latest.valid_utc) / pd.Timedelta(hours=1)
    ready = history.temp_mean.shift().rolling(7, min_periods=1).count().ge(4) & (
        dates >= dates[0] + pd.Timedelta(days=7)
    )
    features = features.loc[ready & (issue <= as_of) & age.between(0, 4)].rename_axis("issue_date")
    start = (
        pd.Timestamp(as_of.tz_convert(ZONE).date()) - pd.Timedelta(days=7)
        if recent
        else START.tz_localize(None).normalize()
    )
    for name, frame in (("features", features), ("actuals", actuals)):
        table = frame.loc[start:].reset_index()
        key = frame.index.name
        table[key] = table[key].dt.strftime("%Y-%m-%d")
        path = PROCESSED / f"{name}.csv"
        if recent and path.exists():
            old = pd.read_csv(path, dtype={key: str}, keep_default_na=False)
            if "weather" in old:
                old["weather"] = old.weather.replace({"sunny": "dry", "cloudy": "dry"})
            table = pd.concat([old.loc[old[key] < str(start.date())], table], ignore_index=True)
        write_csv(table, path, float_format="%.6f", date_format="%Y-%m-%d")
        merged = table

    merged.index = pd.to_datetime(merged.pop("target_date"))
    cols = ["expected_hours", "temp_hours", "weather_hours", "temp_f"]
    merged[cols] = merged[cols].apply(pd.to_numeric, errors="coerce")

    daily = merged.assign(
        unknown_weather_days=merged.weather.fillna("").eq(""),
        **{f"{label}_days": merged.weather.eq(label) for label in WEATHER},
    )
    counts = daily.groupby(daily.index.year.rename("year")).agg(
        calendar_days=("expected_hours", "size"),
        expected_hours=("expected_hours", "sum"),
        temperature_observed_hours=("temp_hours", "sum"),
        usable_weather_hours=("weather_hours", "sum"),
        complete_temp_days=("temp_f", "count"),
        **{col: (col, "sum") for col in daily if col.endswith("_days")},
    )
    write_csv(counts.reset_index(), PROCESSED / "quality.csv", float_format="%.6f", date_format="%Y-%m-%d")
    print(
        f"Prepared {len(features):,} issue rows, {len(actuals):,} target days. "
        f"As-of {format_utc(as_of)}."
    )
