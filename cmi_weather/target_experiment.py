"""Compare direct and change-based next-day temperature regression on matched dates.

Run from the project root with python -m cmi_weather.target_experiment.
"""

import numpy as np
import pandas as pd

from .model_evaluation import temperature_metrics
from .modeling import (FAMILY_CANDIDATES, HOLDOUT_END, HOLDOUT_START, KEY_FIELDS,
                       OUTPUT, SEED, VALIDATION_YEARS, eligible_training_mask, feature_matrix,
                       fit_model, horizon_frame, load_tables, predictors, write_csv, write_json)


ANCHOR = "temp_mean_to_cutoff"
METHODS = ("direct", "delta")
TIE_TOLERANCE_F = 1e-6


def select_targets(validation):
    """Choose using equally weighted annual MAEs; a numerical tie goes to direct."""
    means = {}
    by_family = {}
    for family in FAMILY_CANDIDATES:
        means[family] = {method: float(np.mean([
            fold["scores"][family][method]["mae_f"] for fold in validation.values()
        ])) for method in METHODS}
        method = "delta" if means[family]["delta"] < means[family]["direct"] - TIE_TOLERANCE_F else "direct"
        by_family[family] = {"method": method, "mean_validation_mae_f": means[family][method]}
    candidates = [{"family": family, "method": method, "mean_validation_mae_f": score}
                  for family, scores in means.items() for method, score in scores.items()]
    best_score = min(c["mean_validation_mae_f"] for c in candidates)
    tied = [c for c in candidates if c["mean_validation_mae_f"] <= best_score + TIE_TOLERANCE_F]
    overall = min(tied, key=lambda c: (c["method"] != "direct", c["mean_validation_mae_f"], c["family"] != "baseline"))
    return {"metric": "unweighted mean annual validation MAE in degrees F", "tie_tolerance_f": TIE_TOLERANCE_F,
            "tie_preference": "direct", "mean_validation_mae_f": means, "by_family": by_family, "overall": overall}


def score_period(data, X, first_target, last_target):
    eligible = np.isfinite(data.temp_f) & np.isfinite(data[ANCHOR])
    training_period = eligible_training_mask(data, first_target, 1)
    train = training_period & eligible
    period = data.target_date.between(first_target, last_target)
    test = period & eligible
    if not test.any() or not train.any():
        raise ValueError(f"No paired training or scoring dates for {first_target} through {last_target}.")
    paired = data.loc[test, ["issue_date", "target_date", "last_observation_utc", ANCHOR, "temp_f"]].rename(
        columns={ANCHOR: "anchor_f", "temp_f": "actual_temp_f"}).copy()
    paired["actual_delta_f"] = paired.actual_temp_f - paired.anchor_f
    period_report = {
        "start_date": first_target, "end_date": last_target,
        "candidate_days": (pd.Timestamp(last_target) - pd.Timestamp(first_target)).days + 1,
        "issue_feature_days": int(period.sum()), "paired_days": len(paired),
        "usable_temperature_days_before_anchor_filter": int((period & np.isfinite(data.temp_f)).sum()),
        "train_days": int(train.sum()), "last_train_target": data.loc[train, "target_date"].max(),
        "train_days_excluded_for_missing_anchor": int((training_period & np.isfinite(data.temp_f) & ~eligible).sum()),
        "scores": {},
    }
    for family, names in FAMILY_CANDIDATES.items():
        scores = period_report["scores"][family] = {}
        for method in METHODS:
            # Every fit has its own preprocessor, fitted exclusively on this fold.
            response = data.loc[train, "temp_f"]
            if method == "delta":
                response = response - data.loc[train, ANCHOR]
            pipe = predictors("temperature")[names["temperature"]]
            fit_model(pipe, X.loc[train], response, "temperature")
            result = pipe.predict(X.loc[test])
            if method == "delta":
                paired[f"{family}_predicted_delta_f"] = result
                result = result + paired.anchor_f.to_numpy()
            if not np.isfinite(result).all():
                raise ValueError(f"Nonfinite {family} {method} predictions in {first_target}.")
            column = f"{family}_{method}_temp_f"
            paired[column] = result
            scores[method] = temperature_metrics(paired, column)
    return period_report, paired


def production_comparison(paired, path):
    if not path.is_file():
        return {"available": False}
    prior = pd.read_csv(path)
    prior = prior.loc[prior.lead_days.eq(1) & prior.temperature_pair].copy()
    common = paired.merge(prior, on=["target_date", "issue_date"], validate="one_to_one", suffixes=("", "_production"))
    if common.empty:
        return {"available": True, "paired_days": 0, "production_days": len(prior)}
    if not np.array_equal(common.last_observation_utc, common.last_observation_utc_production):
        raise ValueError("Archived forecasts use different last observation times.")
    if not np.allclose(common.actual_temp_f, common.actual_temp_f_production, atol=1e-8, rtol=0):
        raise ValueError("Archived forecasts use different observed daily temperatures.")
    return {
        "available": True, "production_days": len(prior), "experiment_days": len(paired), "paired_days": len(common),
        "production_model_versions": sorted(common.model_version.unique().tolist()),
        "max_absolute_difference_f": {
            family: float((common[f"{family}_direct_temp_f"] - common[f"{family}_temp_f"]).abs().max())
            for family in FAMILY_CANDIDATES},
    }


def main():
    features, actuals = load_tables()
    data = horizon_frame(features, 1).merge(actuals[["target_date", "temp_f"]], on="target_date",
                                             how="left", validate="one_to_one")
    columns = sorted(set(features.columns) - KEY_FIELDS) + ["target_season_sin", "target_season_cos"]
    X = feature_matrix(data, columns)
    report = {
        "lead_days": 1, "temperature_unit": "F", "anchor_feature": ANCHOR,
        "delta_definition": "target-day observed mean minus issue-day mean observed up to 19:45 America/Chicago",
        "seed": SEED, "feature_columns": columns,
        "families": {family: names["temperature"] for family, names in FAMILY_CANDIDATES.items()},
        "validation": {},
    }
    # At the first holdout issue (Dec 31, 20:00) the Dec 31 daily mean is still unavailable.
    last_development_date = (pd.Timestamp(HOLDOUT_START) - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    for year in VALIDATION_YEARS:
        end = min(f"{year}-12-31", last_development_date)
        print(f"Fitting paired validation year {year}", flush=True)
        report["validation"][str(year)], _ = score_period(data, X, f"{year}-01-01", end)
    report["selection"] = select_targets(report["validation"])
    print("Frozen validation choice:", report["selection"]["overall"], flush=True)
    report["holdout"], predictions = score_period(data, X, HOLDOUT_START, HOLDOUT_END)
    report["production_direct_check"] = production_comparison(predictions, OUTPUT / "predictions/test_predictions.csv")
    directory = OUTPUT / "metrics"
    write_csv(predictions, directory / "temperature_target_predictions.csv")
    write_json(report, directory / "temperature_target_experiment.json")
    for family, methods in report["holdout"]["scores"].items():
        print(family, methods)


if __name__ == "__main__":
    main()
