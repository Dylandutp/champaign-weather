import argparse
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
import json
from zoneinfo import ZoneInfo

import pandas as pd

from preprocess import PROCESSED, ROOT, WEATHER, ZONE, prepare_inputs, write_json
from test import FAMILIES, load_model, predict

ARCHIVE = ROOT / "output/predictions/web"
FIRST_DAY = date(2026, 1, 1)
LOCAL = ZoneInfo(ZONE)
DRY_LABELS = {"sunny", "cloudy"}
DESIGN = "linear-forest-v1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_day(history, day):
    return history.setdefault(str(day), {"target_date": str(day), "forecasts": [], "actual": None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge as-of forecasts with revisable observations.")
    parser.add_argument(
        "--bootstrap", action="store_true", help="Reconstruct missing historical entries from the full tables."
    )
    args = parser.parse_args()

    index = ARCHIVE / "index.json"
    months = read_json(index)["months"] if index.exists() else []
    history = {
        day: record
        for month in months
        for day, record in read_json(ARCHIVE / f"{month}.json")["days"].items()
    }
    if not history and not args.bootstrap:
        parser.error(
            "No archive present. Restore the data branch, or run --bootstrap with the full observation tables."
        )

    for record in history.values():
        actual = record["actual"]
        if actual is not None:
            if actual.get("weather") in DRY_LABELS:
                actual["weather"] = "dry"
            if "temp_f" not in actual and "temp_c" in actual:
                celsius = actual.pop("temp_c")
                actual["temp_f"] = None if celsius is None else round(celsius * 1.8 + 32, 6)

        comparison = record.get("comparison")
        entries = [(entry, False) for entry in record["forecasts"]]
        if comparison:
            entries.append((comparison, True))
        forecasts = []
        for entry, is_comparison in entries:
            if not is_comparison and "temperature_f" not in entry and "temperature_c" in entry:
                if args.bootstrap and entry["kind"] == "backtest":
                    continue
                entry["temperature_f"] = round(entry["temperature_c"] * 1.8 + 32, 6)
            forecasts_by_family = [entry["baseline"], entry["advanced"]] if is_comparison else [entry]
            for values in forecasts_by_family:
                probabilities = values.get("probabilities", {})
                if DRY_LABELS.isdisjoint(probabilities):
                    continue
                values["probabilities"] = {
                    "dry": probabilities["sunny"] + probabilities["cloudy"],
                    "rainy": probabilities["rainy"],
                    "snowy": probabilities["snowy"],
                }
                if values["weather"] in DRY_LABELS:
                    values["weather"] = "dry"
                entry["weather_grouped_from_legacy"] = True

            if args.bootstrap and entry.get("weather_grouped_from_legacy") and entry["kind"] == "backtest":
                if is_comparison:
                    del record["comparison"]
            elif not is_comparison:
                forecasts.append(entry)
        record["forecasts"] = forecasts

    features, actuals = (pd.read_csv(PROCESSED / name) for name in ("features.csv", "actuals.csv"))
    now = datetime.now(timezone.utc)
    model = load_model()
    selection = ""
    for task in ("temperature", "weather"):
        codes = {model["family_candidates"][family][task]: code for code, family in FAMILIES.items()}
        selection += codes[model["metadata"][1][task]["candidate"]]

    for record in history.values():
        comparison = record.get("comparison")
        if (
            comparison
            and comparison["model_version"] == model["version"]
            and not comparison.get("weather_grouped_from_legacy")
        ):
            comparison["design"] = DESIGN

    local_now = now.astimezone(LOCAL)
    today = local_now.date()
    last_issue = today - timedelta(days=local_now.hour < 20)
    since = FIRST_DAY if args.bootstrap else max(FIRST_DAY, today - timedelta(days=3))
    dates = pd.to_datetime(actuals.target_date).dt.date
    for row in actuals.loc[(dates >= since) & (dates < today)].itertuples(index=False):
        day = date.fromisoformat(str(row.target_date))
        ensure_day(history, day)["actual"] = {
            "temp_f": None if pd.isna(row.temp_f) else round(float(row.temp_f), 4),
            "weather": None if pd.isna(row.weather) else str(row.weather),
            "temp_reason": row.temp_reason,
            "weather_reason": row.weather_reason,
            "hours": int(row.temp_hours),
            "expected_hours": int(row.expected_hours),
        }

    for lead in (1, 2):
        first_issue = FIRST_DAY - timedelta(days=lead)
        if not args.bootstrap:
            first_issue = max(first_issue, last_issue - timedelta(days=3))
        selected = features.loc[features.issue_date.between(str(first_issue), str(last_issue))]
        days = pd.to_datetime(selected.issue_date) + pd.Timedelta(days=lead)
        records = [ensure_day(history, day) for day in days.dt.strftime("%Y-%m-%d")]

        for is_comparison in ((True, False) if lead == 1 else (False,)):
            if is_comparison:
                pending = selected.loc[
                    [(record.get("comparison") or {}).get("design") != DESIGN for record in records]
                ]
            else:
                pending = selected.loc[
                    [all(f["lead_days"] != lead for f in record["forecasts"]) for record in records]
                ]
            if pending.empty:
                continue

            columns = model["metadata"][lead]["temperature"]["features"]
            dated_features, matrix = prepare_inputs(pending, lead, columns)
            if is_comparison:
                baseline = predict(
                    model, dated_features, matrix, lead, family="baseline"
                )
                advanced = predict(
                    model, dated_features, matrix, lead, family="advanced"
                )
                keys = ["issue_date", "target_date", "last_observation_utc", "model_version"]
                if not baseline[keys].equals(advanced[keys]):
                    raise ValueError(
                        "Model comparison requires matching dates, observation cutoffs and model versions."
                    )
                forecasts = zip(baseline.itertuples(index=False), advanced.itertuples(index=False))
            else:
                predicted = predict(model, dated_features, matrix, lead)
                forecasts = ((row,) for row in predicted.itertuples(index=False))

            for rows in forecasts:
                row = rows[0]
                record = ensure_day(history, row.target_date)
                issue = datetime.combine(date.fromisoformat(row.issue_date), time(20), LOCAL)
                live = issue.date() == today and now >= issue
                issuance = {
                    "lead_days": lead,
                    "model_version": row.model_version,
                    "issue_time": issue.isoformat(),
                    "observation_cutoff": issue.replace(hour=19, minute=45).isoformat(),
                    "last_observation_utc": str(row.last_observation_utc),
                    "published_at": now.isoformat() if live else None,
                    "kind": "live" if live else "backtest",
                }
                values = [
                    {
                        "temperature_f": round(float(result.temp_f), 4),
                        "weather": result.weather,
                        "probabilities": {c: float(getattr(result, f"p_{c}")) for c in WEATHER},
                    }
                    for result in rows
                ]
                if is_comparison:
                    previous = record.get("comparison")
                    if previous and previous["kind"] == "live":
                        record.setdefault("previous_comparisons", []).append(previous)
                    record["comparison"] = {
                        **issuance,
                        "design": DESIGN,
                        "baseline": values[0],
                        "advanced": values[1],
                    }
                else:
                    record["forecasts"].append({**values[0], **issuance})

    recent_start = str(today - timedelta(days=8))
    grouped, recent, latest_complete = defaultdict(dict), [], None
    for key, record in sorted(history.items()):
        grouped[key[:7]][key] = record
        actual = record["actual"]
        if (
            actual is not None
            and actual["temp_f"] is not None
            and actual["weather"] is not None
            and (record.get("comparison") or {}).get("design") == DESIGN
        ):
            latest_complete = key
        if key >= recent_start:
            recent.append(record)

    for month, days in grouped.items():
        write_json({"days": days}, ARCHIVE / f"{month}.json")
    write_json(
        {
            "start_date": str(FIRST_DAY),
            "temperature_unit": "F",
            "weather_classes": list(WEATHER),
            "design": DESIGN,
            "updated_at": now.isoformat(),
            "validation_selected": selection,
            "latest_complete_date": latest_complete,
            "months": sorted(grouped),
            "forecasts": recent,
        },
        index,
    )
    print(f"Published {len(history)} calendar dates in {ARCHIVE}")
