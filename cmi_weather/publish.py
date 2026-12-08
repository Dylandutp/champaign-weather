"""Merge as-of forecasts with revisable observations. The archive is append-only for forecasts."""
import argparse
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .modeling import WEATHER, forecast, load_bundle, write_json

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "input/processed"
ARCHIVE = ROOT / "output/predictions/web"
FIRST_DAY = date(2026, 1, 1)
LOCAL = ZoneInfo("America/Chicago")


def group_legacy_weather(values):
    probabilities = values.get("probabilities", {})
    if "sunny" not in probabilities and "cloudy" not in probabilities:
        return False
    values["probabilities"] = {"dry": probabilities["sunny"] + probabilities["cloudy"],
                               "rainy": probabilities["rainy"], "snowy": probabilities["snowy"]}
    if values["weather"] in ("sunny", "cloudy"):
        values["weather"] = "dry"
    return True


def migrate_forecast(entry, families, rebuild_backtests):
    grouped = entry.get("weather_grouped_from_legacy", False)
    for values in families:
        if group_legacy_weather(values):
            grouped = True
    if grouped:
        entry["weather_grouped_from_legacy"] = True
    # Keep the category that was actually issued even if combining the two
    # probabilities would have changed the winner. Backtests can be retrained.
    return not (grouped and rebuild_backtests and entry["kind"] == "backtest")


def read_history(directory, *, rebuild_legacy_backtests=False):
    history = {}
    index = directory / "index.json"
    if index.exists():
        months = json.loads(index.read_text(encoding="utf-8"))["months"]
        for month in months:
            history.update(json.loads((directory / f"{month}.json").read_text(encoding="utf-8"))["days"])
    for record in history.values():
        actual = record["actual"]
        if actual is not None and actual.get("weather") in ("sunny", "cloudy"):
            actual["weather"] = "dry"
        if actual is not None and "temp_f" not in actual and "temp_c" in actual:
            value = actual.pop("temp_c")
            actual["temp_f"] = None if value is None else round(value * 1.8 + 32, 6)
        forecasts = []
        for entry in record["forecasts"]:
            if "temperature_f" not in entry and "temperature_c" in entry:
                # Rebuild only pre-launch backtests. A previously issued forecast
                # retains its original value, issue date and model provenance.
                if rebuild_legacy_backtests and entry["kind"] == "backtest":
                    continue
                entry["temperature_f"] = round(entry["temperature_c"] * 1.8 + 32, 6)
            if migrate_forecast(entry, [entry], rebuild_legacy_backtests):
                forecasts.append(entry)
        record["forecasts"] = forecasts
        comparison = record.get("comparison")
        if comparison and not migrate_forecast(comparison, [comparison["baseline"], comparison["advanced"]],
                                               rebuild_legacy_backtests):
            del record["comparison"]
    return history


def record_for(history, day):
    return history.setdefault(str(day), {"target_date": str(day), "forecasts": [], "actual": None})


def forecast_values(row):
    return {
        "temperature_f": round(float(row.temp_f), 4), "weather": row.weather,
        "probabilities": {c: float(getattr(row, f"p_{c}")) for c in WEATHER},
    }


def issuance(row, lead, now):
    issue = datetime.combine(date.fromisoformat(row.issue_date), time(20), LOCAL)
    live = issue.date() == now.astimezone(LOCAL).date() and now >= issue
    return {
        "lead_days": lead, "model_version": row.model_version, "issue_time": issue.isoformat(),
        "observation_cutoff": issue.replace(hour=19, minute=45).isoformat(),
        "last_observation_utc": str(row.last_observation_utc),
        "published_at": now.isoformat() if live else None, "kind": "live" if live else "backtest",
    }


def add_comparisons(history, selected, bundle, now):
    targets = pd.to_datetime(selected.issue_date) + pd.Timedelta(days=1)
    pending = selected.loc[[not history.get(day, {}).get("comparison") for day in targets.dt.strftime("%Y-%m-%d")]]
    if pending.empty:
        return
    baseline = forecast(bundle, pending, 1, family="baseline")
    advanced = forecast(bundle, pending, 1, family="advanced")
    keys = ["issue_date", "target_date", "last_observation_utc", "model_version"]
    if not baseline[keys].equals(advanced[keys]):
        raise ValueError("Model comparison requires matching dates, observation cutoffs and bundle versions.")
    for base, adv in zip(baseline.itertuples(index=False), advanced.itertuples(index=False)):
        record_for(history, base.target_date)["comparison"] = {
            **issuance(base, 1, now), "baseline": forecast_values(base), "advanced": forecast_values(adv),
        }


def snapshot(history, features, actuals, bundle, now, bootstrap=False):
    local_now = now.astimezone(LOCAL)
    today = local_now.date()
    last_issue = today if local_now.hour >= 20 else today-timedelta(days=1)
    # Refresh three completed target days; historical observations are initialized once.
    since = FIRST_DAY if bootstrap else max(FIRST_DAY, today-timedelta(days=3))
    for row in actuals.itertuples(index=False):
        d = date.fromisoformat(str(row.target_date))
        if not since <= d < today:
            continue
        record_for(history, d)["actual"] = {
            "temp_f": None if pd.isna(row.temp_f) else round(float(row.temp_f), 4),
            "weather": None if pd.isna(row.weather) else str(row.weather),
            "temp_reason": row.temp_reason, "weather_reason": row.weather_reason,
            "hours": int(row.temp_hours), "expected_hours": int(row.expected_hours),
        }
    for lead in (1, 2):
        first_issue = FIRST_DAY - timedelta(days=lead)
        if not bootstrap:
            first_issue = max(first_issue, last_issue-timedelta(days=3))
        selected = features.loc[features.issue_date.between(str(first_issue), str(last_issue))]
        if lead == 1:
            add_comparisons(history, selected, bundle, now)
        pending = []
        for item in selected.itertuples():
            target = date.fromisoformat(item.issue_date) + timedelta(days=lead)
            if not any(f["lead_days"] == lead for f in record_for(history, target)["forecasts"]):
                pending.append(item.Index)
        if not pending:
            continue
        for row in forecast(bundle, features.loc[pending], lead).itertuples(index=False):
            record_for(history, row.target_date)["forecasts"].append({
                **forecast_values(row), **issuance(row, lead, now),
            })
    return history


def save_history(history, directory, now, comparison_metrics=None):
    today = now.astimezone(LOCAL).date()
    grouped = {}
    complete = []
    recent = []
    for key, record in sorted(history.items()):
        grouped.setdefault(key[:7], {})[key] = record
        actual = record["actual"]
        if (actual is not None and actual["temp_f"] is not None and actual["weather"] is not None
                and record.get("comparison")):
            complete.append(key)
        if key >= str(today-timedelta(days=8)):
            recent.append(record)
    for month, days in grouped.items():
        write_json({"days": days}, directory / f"{month}.json")
    index = directory / "index.json"
    if comparison_metrics is None and index.exists():
        previous = json.loads(index.read_text(encoding="utf-8"))
        if previous.get("weather_classes") == list(WEATHER):
            comparison_metrics = previous.get("comparison_metrics")
    write_json({"start_date": str(FIRST_DAY), "temperature_unit": "F", "weather_classes": list(WEATHER),
                "updated_at": now.isoformat(),
                "comparison_metrics": comparison_metrics,
                "latest_complete_date": max(complete, default=None), "months": sorted(grouped),
                "forecasts": recent}, index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Reconstruct missing historical entries from the full tables.")
    args = parser.parse_args()
    history = read_history(ARCHIVE, rebuild_legacy_backtests=args.bootstrap)
    if not history and not args.bootstrap:
        parser.error("No archive present. Restore the data branch, or run --bootstrap with the full observation tables.")
    features = pd.read_csv(PROCESSED / "features.csv")
    actuals = pd.read_csv(PROCESSED / "actuals.csv")
    now = datetime.now(timezone.utc)
    bundle = load_bundle()
    metrics_path = ROOT / "output/metrics/proposal_comparison.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
    if metrics is not None and metrics["model_version"] != bundle["version"]:
        raise ValueError("Re-run test.py to evaluate the current model families before publication.")
    snapshot(history, features, actuals, bundle, now, args.bootstrap)
    save_history(history, ARCHIVE, now, metrics)
    print(f"Published {len(history)} calendar dates in {ARCHIVE}")


if __name__ == "__main__":
    main()
