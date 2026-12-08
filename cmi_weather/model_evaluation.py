"""Score frozen forecasts against independent weather and temperature labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, fbeta_score,
                             mean_absolute_error, mean_squared_error,
                             precision_recall_fscore_support)

from .modeling import (HOLDOUT_END, HOLDOUT_START, OUTPUT, PROCESSED, WEATHER,
                       forecast, load_bundle, load_tables, write_csv, write_json)


def persistence(issues, actuals):
    """Most recent valid completed local-day mean as of 20:00 on each issue day."""
    known = actuals.dropna(subset=["temp_f"]).sort_values("target_date")
    dates = known.target_date.to_numpy(dtype=str)
    positions = np.searchsorted(dates, np.asarray(issues, dtype=str), side="left") - 1
    values = np.full(len(positions), np.nan)
    good = positions >= 0
    values[good] = known.temp_f.to_numpy(dtype=float)[positions[good]]
    return values


def holdout_predictions(bundle, features, actuals, lead):
    targets = pd.date_range(HOLDOUT_START, HOLDOUT_END)
    frame = pd.DataFrame({"target_date": targets.strftime("%Y-%m-%d"),
                          "issue_date": (targets - pd.Timedelta(days=lead)).strftime("%Y-%m-%d")})
    rows = features.loc[features.issue_date.isin(frame.issue_date)]
    preds = forecast(bundle, rows, lead)
    frame = frame.merge(preds, on=["issue_date", "target_date"], how="left", validate="one_to_one")
    keys = ["issue_date", "target_date"]
    outputs = ["temp_f", "weather", *[f"p_{c}" for c in WEATHER]]
    for family in ("baseline", "advanced"):
        family_preds = forecast(bundle, rows, lead, family=family)[keys + outputs]
        family_preds = family_preds.rename(columns={c: f"{family}_{c}" for c in outputs})
        frame = frame.merge(family_preds, on=keys, how="left", validate="one_to_one")
    frame["lead_days"] = lead
    frame["model_version"] = bundle["version"]
    truth = actuals.rename(columns={"temp_f": "actual_temp_f", "weather": "actual_weather"})
    frame = frame.merge(truth, on="target_date", how="left", validate="one_to_one")
    frame["persistence_temp_f"] = persistence(frame.issue_date, actuals)
    return frame.assign(**proposal_pair_masks(frame))


def proposal_pair_masks(frame):
    """Each task uses its own common set of truth and both candidate predictions."""
    temperatures = frame[["actual_temp_f", "baseline_temp_f", "advanced_temp_f"]]
    conditions = frame[["actual_weather", "baseline_weather", "advanced_weather"]]
    return {"temperature_pair": np.isfinite(temperatures).all(axis=1),
            "weather_pair": conditions.isin(WEATHER).all(axis=1)}


def proposal_comparison(frame, bundle, lead, target_f):
    temperature_pairs = frame.loc[frame.temperature_pair]
    weather_pairs = frame.loc[frame.weather_pair]
    if temperature_pairs.empty or weather_pairs.empty:
        raise ValueError("The model comparison requires paired predictions and observations for each task.")
    report = {"model_version": bundle["version"], "lead_days": lead,
              "start_date": HOLDOUT_START, "end_date": HOLDOUT_END,
              "candidate_days": len(frame), "temperature_days": len(temperature_pairs),
              "weather_days": len(weather_pairs), "weather_labels": list(WEATHER), "temperature_unit": "F",
              "operational_mae_goal_f": target_f if lead == 1 else None}
    majority = bundle["metadata"][lead]["weather"]["majority"]
    for family in ("baseline", "advanced"):
        temperature = temperature_metrics(temperature_pairs, f"{family}_temp_f")
        weather = weather_metrics(weather_pairs, majority, f"{family}_weather")
        names = bundle["family_candidates"][family]
        report[family] = {"temperature_model": names["temperature"], "weather_model": names["weather"],
                          "mae_f": temperature["mae_f"], "rmse_f": temperature["rmse_f"],
                          "macro_f1": weather["macro_f1"], "accuracy": weather["accuracy"],
                          "classes": weather["classes"], "confusion_labels": weather["confusion_labels"],
                          "confusion_matrix": weather["confusion_matrix"]}
    # The stated goal applies only to the next-day forecast. Score before rounding.
    report["proposal_temperature_target"] = None if lead != 1 else {
        "threshold_f": target_f, "operator": "<",
        "met_by_family": {family: report[family]["mae_f"] < target_f for family in ("baseline", "advanced")}}
    return report


def attach_nws(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Use only quantifiable, same-hour, as-issued references; input is extracted at CMI."""
    if not path.is_file():
        return frame.assign(nws_temp_f=np.nan, nws_issue_time=None)
    nws = pd.read_csv(path)
    required = ["target_date", "nws_temp_f", "issue_time", "valid_hours"]
    if not set(required).issubset(nws.columns):
        raise ValueError(f"NWS file requires {required}")
    rows = frame[["target_date", "issue_date", "temp_hours"]].merge(
        nws[required], on="target_date", how="inner")
    has_zone = rows.issue_time.astype(str).str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True)
    issued = pd.to_datetime(rows.issue_time, utc=True, errors="coerce")
    cutoff = pd.to_datetime(rows.issue_date + " 20:00").dt.tz_localize("America/Chicago")
    same_hours = rows.valid_hours.eq(rows.temp_hours) & rows.valid_hours.gt(0)
    eligible = rows.loc[has_zone & issued.le(cutoff) & same_hours & np.isfinite(rows.nws_temp_f)].copy()
    eligible["nws_issue_time"] = issued.loc[eligible.index]
    eligible = eligible.sort_values("nws_issue_time").drop_duplicates("target_date", keep="last")
    return frame.merge(eligible[["target_date", "nws_temp_f", "nws_issue_time"]],
                       on="target_date", how="left", validate="one_to_one")


def temperature_metrics(frame, prediction):
    pairs = frame[["actual_temp_f", prediction]].dropna()
    if pairs.empty:
        return {"n": 0, "mae_f": None, "rmse_f": None}
    return {"n": len(pairs),
            "mae_f": float(mean_absolute_error(pairs.actual_temp_f, pairs[prediction])),
            "rmse_f": float(np.sqrt(mean_squared_error(pairs.actual_temp_f, pairs[prediction])))}


def reference_scores(frame):
    paired = frame.dropna(subset=["actual_temp_f", "temp_f", "persistence_temp_f"])
    nws_paired = paired.dropna(subset=["nws_temp_f"])
    return {
        "all_model_vs_persistence_days": {
            "model": temperature_metrics(paired, "temp_f"),
            "persistence": temperature_metrics(paired, "persistence_temp_f")},
        "all_three_on_identical_days_and_hours": {
            name: temperature_metrics(nws_paired, col) for name, col in
            [("model", "temp_f"), ("persistence", "persistence_temp_f"), ("NWS", "nws_temp_f")]},
        "nws_paired_days": len(nws_paired),
        "evaluated_days_without_nws_pair": len(paired) - len(nws_paired),
    }


def weather_metrics(frame, majority, prediction="weather"):
    paired = frame[["actual_weather", prediction]].dropna()
    true, pred = paired.actual_weather, paired[prediction]
    if paired.empty:
        raise ValueError("No weather forecasts and labels overlap in the holdout.")
    if majority not in WEATHER or not paired.isin(WEATHER).all().all():
        raise ValueError(f"Evaluation expects weather labels {', '.join(WEATHER)}.")
    prec, recall, f1, support = precision_recall_fscore_support(true, pred, labels=WEATHER, zero_division=0)
    f2 = fbeta_score(true, pred, labels=WEATHER, average=None, beta=2, zero_division=0)
    by_class = [{"weather": cat, "precision": float(prec[k]), "recall": float(recall[k]),
                 "f1": float(f1[k]), "f2": float(f2[k]), "support": int(support[k])}
                for k, cat in enumerate(WEATHER)]
    baseline = [majority] * len(paired)
    return {
        "n": len(paired), "macro_f1": float(f1.mean()), "accuracy": float(np.mean(true == pred)),
        "majority_class": majority,
        "majority_macro_f1": float(f1_score(true, baseline, labels=WEATHER, average="macro", zero_division=0)),
        "classes": by_class, "confusion_labels": list(WEATHER),
        "confusion_matrix": confusion_matrix(true, pred, labels=WEATHER).tolist(),
    }


def chart_temperature(fahrenheit, unit, *, difference=False):
    """Convert native °F for plotting; subtraction of 32 applies only to absolute temperatures."""
    if unit == "F":
        return fahrenheit
    if unit != "C":
        raise ValueError(f"Unsupported display unit: {unit}")
    return (fahrenheit if difference else fahrenheit - 32) * 5 / 9


def save_figures(primary, scores, refs, comparison, target_f, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 160, "figure.facecolor": "white"})

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(directory / name, bbox_inches="tight")
        plt.close(fig)

    actual_color, model_color, reference_color = "#263746", "#117e8b", "#c16b34"
    dates = pd.to_datetime(primary.target_date)
    grouped = refs["all_three_on_identical_days_and_hours"]
    errors_f = [grouped[key]["mae_f"] for key in ["model", "persistence", "NWS"]]
    paired = refs["nws_paired_days"]
    if not paired:
        base = refs["all_model_vs_persistence_days"]
        errors_f = [base["model"]["mae_f"], base["persistence"]["mae_f"], None]
    n = paired or refs["all_model_vs_persistence_days"]["model"]["n"]
    for unit, suffix in [("F", ""), ("C", "_c")]:
        fig, ax = plt.subplots(figsize=(6.7, 3.9))
        target = chart_temperature(target_f, unit, difference=True)
        goal = f"Goal: MAE < {target_f:g} °F"
        if unit == "C":
            goal += f" (≈ {target:.2f} °C)"
        x = np.arange(2)
        for family, name, offset, color in [
            ("baseline", "Linear regression", -.19, actual_color),
            ("advanced", "Random forest regressor", .19, model_color),
        ]:
            values = [chart_temperature(comparison[family][m], unit, difference=True) for m in ("mae_f", "rmse_f")]
            bars = ax.bar(x + offset, values, width=.36, label=name, color=color)
            ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(xticks=x, xticklabels=["MAE", "RMSE"], ylabel=f"Error (°{unit}), lower is better",
               title=f"Next-day temperature models on {comparison['temperature_days']} paired days")
        ax.hlines(target, -.4, .4, colors="#7c5065", linestyles="--", linewidth=1.8, label=goal)
        ax.margins(y=.18)
        ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5,-.11))
        finish(fig, f"proposal_temperature{suffix}.png")

        fig, ax = plt.subplots(figsize=(9, 3.7))
        ax.plot(dates, chart_temperature(primary.actual_temp_f, unit),
                color=actual_color, linewidth=1.0, alpha=.8, label="Observed")
        ax.plot(dates, chart_temperature(primary.temp_f, unit),
                color=model_color, linewidth=1.1, label="Forecast")
        ax.set(title="CMI next-day mean temperature, 2026 holdout", ylabel=f"Daily mean (°{unit})")
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.legend(frameon=False, ncol=2)
        ax.grid(axis="y", alpha=.18)
        finish(fig, f"temperature_timeseries{suffix}.png")

        fig, ax = plt.subplots(figsize=(7.7, 3.8))
        values = [chart_temperature(v, unit, difference=True) if v is not None else None for v in errors_f]
        bars = ax.bar(["Selected model", "Persistence", "NWS (NDFD)"],
                      [v if v is not None else 0 for v in values], color=[model_color, actual_color, reference_color])
        ax.bar_label(bars, labels=[f"{v:.2f}" if v is not None else "No matched data" for v in values], padding=4)
        ax.axhline(target, color="#7c5065", linestyle="--", label=goal)
        ax.set_ylim(0, max([target] + [v for v in values if v is not None]) * 1.25)
        ax.set(title=f"Next-day mean absolute error on {n} paired days", ylabel=f"MAE (°{unit}), lower is better")
        ax.legend(frameon=False)
        finish(fig, f"temperature_mae{suffix}.png")

    fig, ax = plt.subplots(figsize=(8.4, 4))
    x = np.arange(len(WEATHER) + 1)
    for family, name, offset, color in [
        ("baseline", "Logistic regression", -.19, actual_color),
        ("advanced", "Random forest classifier", .19, model_color),
    ]:
        item = comparison[family]
        values = [item["macro_f1"], *[row["f1"] for row in item["classes"]]]
        bars = ax.bar(x + offset, values, width=.36, label=name, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set(xticks=x, xticklabels=["Macro F1", *[w.title() for w in WEATHER]], ylim=(0, 1.06),
           ylabel="F1 score, higher is better",
           title=f"Next-day weather models on {comparison['weather_days']} paired days")
    ax.legend(frameon=False, ncol=2, loc="upper center")
    finish(fig, "proposal_weather.png")

    matrix = np.asarray(scores["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, str(count), ha="center", va="center",
                color="white" if count > matrix.max() * .55 else "#152532")
    fig.colorbar(image, ax=ax, label="Days", shrink=.85)
    labels = [name.title() for name in scores["confusion_labels"]]
    ticks = range(len(labels))
    ax.set(xticks=ticks, xticklabels=labels, yticks=ticks, yticklabels=labels,
           title="Next-day weather classification", xlabel="Forecast", ylabel="Observed")
    finish(fig, "weather_confusion_matrix.png")

    data = pd.DataFrame(scores["classes"])
    fig, (ax, support_ax) = plt.subplots(2, 1, figsize=(7.6, 5), sharex=True,
                                         gridspec_kw={"height_ratios": [2, 1]})
    x = np.arange(len(data))
    for offset, key, color in [(-.30, "precision", model_color), (-.10, "recall", reference_color),
                               (.10, "f1", actual_color), (.30, "f2", "#92638b")]:
        ax.bar(x + offset, data[key], width=.18, color=color, label=key.capitalize())
    ax.set(title="Next-day weather scores by observed class", ylim=(0, 1.05), ylabel="Score")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.05), ncol=4)
    bars = support_ax.bar(x, data.support, color="#91a8b3", width=.52)
    support_ax.bar_label(bars, padding=2)
    support_ax.set(xticks=x, xticklabels=data.weather.str.title(), ylabel="Test days", ylim=(0, max(data.support) * 1.24))
    support_ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
    finish(fig, "weather_class_scores.png")


def read_targets():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    with Path(__file__).with_name("config.toml").open("rb") as handle:
        settings = tomllib.load(handle)["evaluation"]
    temp = float(settings["temperature_mae_target_f"])
    weather = float(settings["weather_macro_f1_target"])
    if not np.isfinite(temp) or temp <= 0 or not (0 <= weather <= 1):
        raise ValueError("Expected a positive MAE goal and an F1 goal between zero and one.")
    return temp, weather


def evaluate():
    features, actuals = load_tables()
    bundle = load_bundle()
    target_f, target_f1 = read_targets()
    nws_path = PROCESSED / "nws_daily.csv"
    report = {"model_version": bundle["version"], "period": [HOLDOUT_START, HOLDOUT_END],
              "temperature_mae_target_f": target_f, "weather_macro_f1_target": target_f1,
              "main_lead_days": 1, "weather_labels": list(WEATHER), "horizons": {}}
    frames = []
    for lead in (1, 2):
        frame = holdout_predictions(bundle, features, actuals, lead)
        comparison = proposal_comparison(frame, bundle, lead, target_f)
        temperature = temperature_metrics(frame, "temp_f")
        if temperature["n"] == 0:
            raise ValueError("No temperature predictions and labels overlap in the holdout.")
        weather = weather_metrics(frame, bundle["metadata"][lead]["weather"]["majority"])
        result = {
            "candidate_days": len(frame), "temperature": temperature, "weather": weather,
            "proposal_comparison": comparison,
            "unscored_temperature_days": len(frame) - temperature["n"],
            "unscored_weather_days": len(frame) - weather["n"],
            "temperature_reaches_target": bool(temperature["mae_f"] < target_f) if lead == 1 else None,
            "weather_reaches_reference": bool(weather["macro_f1"] >= target_f1),
        }
        if lead == 1:
            frame = attach_nws(frame, nws_path)
            result["temperature_benchmarks"] = reference_scores(frame)
            write_json(comparison, OUTPUT / "metrics" / "proposal_comparison.json")
            save_figures(frame, weather, result["temperature_benchmarks"], comparison, target_f, OUTPUT / "figures")
        report["horizons"][str(lead)] = result
        frames.append(frame)

    # Validate the target difficulty using genuinely out-of-fold temperature predictions.
    val = pd.read_csv(OUTPUT / "metrics" / "validation_temperature_predictions.csv")
    if set(val.model_version) != {bundle["version"]}:
        raise ValueError("Validation results and model bundle have different versions.")
    val = val.loc[val.lead_days.eq(1) & val.target_date.str.startswith("2025")].copy()
    val.rename(columns={"temp_f": "actual_temp_f", "prediction_f": "temp_f"}, inplace=True)
    val["persistence_temp_f"] = persistence(val.issue_date, actuals)
    val = val.merge(actuals[["target_date", "temp_hours"]], on="target_date", validate="one_to_one")
    val = attach_nws(val, nws_path)
    report["validation_2025_temperature_benchmarks"] = reference_scores(val)
    write_csv(val, OUTPUT / "metrics" / "validation_2025_benchmark_days.csv")
    write_csv(pd.concat(frames, ignore_index=True), OUTPUT / "predictions" / "test_predictions.csv")
    write_json(report, OUTPUT / "metrics" / "test_summary.json")
    for lead, result in report["horizons"].items():
        paired = result["proposal_comparison"]
        for family in ("baseline", "advanced"):
            item = paired[family]
            goal = paired["proposal_temperature_target"]
            status = ""
            if goal is not None:
                verdict = "met" if goal["met_by_family"][family] else "not met"
                status = f" | MAE < {goal['threshold_f']:g} F: {verdict}"
            print(f"+{lead} day {family} | {item['temperature_model']}: MAE {item['mae_f']:.3f} F, "
                  f"RMSE {item['rmse_f']:.3f} F ({paired['temperature_days']} days) | "
                  f"{item['weather_model']}: macro F1 {item['macro_f1']:.3f} ({paired['weather_days']} days){status}")
    print(f"NWS matched holdout days: {report['horizons']['1']['temperature_benchmarks']['nws_paired_days']}")

