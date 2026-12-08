"""Chronological model selection and shared evening forecast inference."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import WEATHER


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "input" / "processed"
OUTPUT = ROOT / "output"
BUNDLE = OUTPUT / "models" / "bundle.joblib"
VALIDATION_YEARS = (2023, 2024, 2025)
HOLDOUT_START = "2026-01-01"
HOLDOUT_END = "2026-11-29"
KEY_FIELDS = {"issue_date", "last_observation_utc"}
TARGETS = {"temperature": "temp_f", "weather": "weather"}
FAMILY_CANDIDATES = {
    "baseline": {"temperature": "linear_regression", "weather": "logistic_regression"},
    "advanced": {"temperature": "random_forest_regression", "weather": "random_forest_classifier"},
}
SEED = 441


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def check_dates(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    frame = frame.copy()
    frame[key] = pd.to_datetime(frame[key], errors="raise").dt.strftime("%Y-%m-%d")
    if frame[key].isna().any() or frame[key].duplicated().any():
        raise ValueError(f"Expected exactly one row per {key}.")
    return frame.sort_values(key).reset_index(drop=True)


def load_tables(directory: Path = PROCESSED):
    features = check_dates(pd.read_csv(directory / "features.csv"), "issue_date")
    actuals = check_dates(pd.read_csv(directory / "actuals.csv"), "target_date")
    if not {"temp_f_latest", "dew_f_latest"}.issubset(features) or "temp_f" not in actuals:
        raise ValueError("Rebuild the processed observation tables with native Fahrenheit temperatures.")
    actuals["weather"] = actuals["weather"].replace({"sunny": "dry", "cloudy": "dry"})
    invalid = set(actuals["weather"].dropna()).difference(WEATHER)
    if invalid:
        raise ValueError(f"Unrecognized weather labels: {sorted(invalid)}")
    return features, actuals


def horizon_frame(features: pd.DataFrame, lead_days: int) -> pd.DataFrame:
    if lead_days not in (1, 2):
        raise ValueError("lead_days must be 1 or 2.")
    data = check_dates(features, "issue_date")
    issues = pd.to_datetime(data["issue_date"]).dt.tz_localize("America/Chicago")
    cutoff = pd.to_datetime(data["issue_date"] + " 19:45").dt.tz_localize("America/Chicago")
    observed = pd.to_datetime(data["last_observation_utc"], utc=True, errors="raise")
    if observed.isna().any() or observed.gt(cutoff).any():
        raise ValueError("An input row has a missing or post-cutoff observation time.")
    # Add calendar days in local wall time; a DST day may have 23 or 25 hours.
    target = issues.dt.tz_localize(None) + pd.Timedelta(days=lead_days)
    data["target_date"] = target.dt.strftime("%Y-%m-%d")
    phase = 2 * np.pi * (target.dt.dayofyear - 1) / np.where(target.dt.is_leap_year, 366, 365)
    data["target_season_sin"] = np.sin(phase)
    data["target_season_cos"] = np.cos(phase)
    return data


def eligible_training_mask(data: pd.DataFrame, first_target: str, lead_days: int) -> pd.Series:
    # A full-day label on the evening the first forecast is issued is still unknown.
    first_issue = pd.Timestamp(first_target) - pd.Timedelta(days=lead_days)
    return data.target_date.ge("2006-01-01") & data.target_date.lt(first_issue.strftime("%Y-%m-%d"))


def predictors(task: str):
    forest_args = dict(n_estimators=100, max_depth=14, min_samples_leaf=5,
                       max_features=0.45, random_state=SEED, n_jobs=4)
    if task == "temperature":
        candidates = [("linear_regression", LinearRegression()),
                      ("random_forest_regression", RandomForestRegressor(**forest_args))]
    else:
        candidates = [("logistic_regression", LogisticRegression(
                          C=0.3, class_weight="balanced", max_iter=1500, random_state=SEED)),
                      ("random_forest_classifier", RandomForestClassifier(
                          class_weight="balanced_subsample", **forest_args))]
    pipelines = {}
    for name, estimator in candidates:
        steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
        if not name.startswith("random"):
            steps.append(("scale", StandardScaler()))
        if name == "linear_regression":
            # Lagged weather features and missingness flags contain linearly
            # dependent columns. Discard numerical null directions before OLS.
            steps.append(("rank_reduction", PCA(n_components=1 - 1e-12, svd_solver="full")))
        steps.append(("model", estimator))
        pipelines[name] = Pipeline(steps)
    return pipelines


def feature_matrix(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    missing = set(columns).difference(data.columns)
    if missing:
        raise ValueError(f"Missing model input columns: {sorted(missing)}")
    return data.loc[:, columns].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)


def fit_model(pipe, x, y, task):
    if x.empty or (task == "weather" and set(y) != set(WEATHER)):
        raise ValueError(f"Insufficient training examples for {task}: {len(y)} rows.")
    with threadpool_limits(limits=1, user_api="blas"):
        return pipe.fit(x, y)


def fit_bundle(features, actuals):
    bundle = {"version": "", "station": "CMI", "timezone": "America/Chicago",
              "temperature_unit": "F", "weather_labels": list(WEATHER), "sklearn_version": sklearn.__version__,
              "family_candidates": FAMILY_CANDIDATES, "candidate_models": {}, "models": {}, "metadata": {}}
    scores, validation_predictions = [], []
    digest = hashlib.sha256(Path(__file__).read_text(encoding="utf-8").encode("utf-8"))
    digest.update(sklearn.__version__.encode())
    for lead in (1, 2):
        data = horizon_frame(features, lead).merge(actuals, on="target_date", how="left", validate="one_to_one")
        cols = sorted(set(features.columns) - KEY_FIELDS) + ["target_season_sin", "target_season_cos"]
        X = feature_matrix(data, cols)
        development = eligible_training_mask(data, HOLDOUT_START, lead)
        snapshot = data.loc[development, ["issue_date", "target_date", *cols, "temp_f", "weather"]]
        digest.update(pd.util.hash_pandas_object(snapshot, index=False).values.tobytes())
        bundle["models"][lead], bundle["metadata"][lead] = {}, {}
        fitted = bundle["candidate_models"][lead] = {}
        for task, target_name in TARGETS.items():
            print(f"Validating +{lead} day {task} models", flush=True)
            task_rows, fold_predictions = [], []
            for year in VALIDATION_YEARS:
                first = f"{year}-01-01"
                train = eligible_training_mask(data, first, lead) & data[target_name].notna()
                # Selecting an algorithm uses labels too. The final validation
                # fold must finish before the first holdout evening forecast.
                valid = development & data.target_date.between(first, f"{year}-12-31") & data[target_name].notna()
                if not valid.any():
                    raise ValueError(f"No validation labels for {task}, {year}.")
                for name, pipe in predictors(task).items():
                    fit_model(pipe, X.loc[train], data.loc[train, target_name], task)
                    pred = pipe.predict(X.loc[valid])
                    true = data.loc[valid, target_name]
                    value = (mean_absolute_error(true, pred) if task == "temperature" else
                             f1_score(true, pred, labels=WEATHER, average="macro", zero_division=0))
                    task_rows.append(dict(lead_days=lead, task=task, candidate=name, validation_year=year,
                                          metric="MAE_F" if task == "temperature" else "macro_F1",
                                          score=float(value), train_n=int(train.sum()), valid_n=int(valid.sum()),
                                          last_train_target=data.loc[train, "target_date"].max(),
                                          last_valid_target=data.loc[valid, "target_date"].max()))
                    if task == "temperature":
                        records = data.loc[valid, ["issue_date", "target_date", "temp_f", "temp_mean_lag1"]].copy()
                        records["prediction_f"], records["candidate"] = pred, name
                        fold_predictions.append(records)
            means = pd.DataFrame(task_rows).groupby("candidate", sort=False).score.mean()
            winner = means.idxmin() if task == "temperature" else means.idxmax()
            scores.extend({**r, "selected": r["candidate"] == winner} for r in task_rows)
            if fold_predictions:
                val_preds = pd.concat(fold_predictions, ignore_index=True)
                val_preds = val_preds.loc[val_preds.candidate.eq(winner)].copy()
                val_preds["lead_days"] = lead
                validation_predictions.append(val_preds)
            train = eligible_training_mask(data, HOLDOUT_START, lead) & data[target_name].notna()
            for name, pipe in predictors(task).items():
                fitted[name] = fit_model(pipe, X.loc[train], data.loc[train, target_name], task)
            bundle["models"][lead][task] = fitted[winner]
            summary = {"candidate": winner, "features": cols, "n_train": int(train.sum()),
                       "train_first_target": data.loc[train, "target_date"].min(),
                       "train_last_target": data.loc[train, "target_date"].max(),
                       "validation_mean": float(means[winner]), "validation_mean_by_candidate": means.to_dict()}
            if task == "weather":
                summary["majority"] = data.loc[train, target_name].value_counts().idxmax()
            bundle["metadata"][lead][task] = summary
    bundle["version"] = "cmi-f-" + digest.hexdigest()[:16]
    return bundle, pd.DataFrame(scores), pd.concat(validation_predictions, ignore_index=True)


def train():
    bundle, scores, validation_preds = fit_bundle(*load_tables())
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    tmp = BUNDLE.with_suffix(".tmp")
    joblib.dump(bundle, tmp, compress=3)
    tmp.replace(BUNDLE)
    metadata = {k: v for k, v in bundle.items() if k not in {"models", "candidate_models"}}
    metadata["python_version"] = platform.python_version()
    metadata["validation_years"] = list(VALIDATION_YEARS)
    metadata["random_seed"] = SEED
    write_json(metadata, BUNDLE.with_name("metadata.json"))
    scores["model_version"] = validation_preds["model_version"] = bundle["version"]
    write_csv(scores, OUTPUT / "metrics" / "validation.csv")
    write_csv(validation_preds, OUTPUT / "metrics" / "validation_temperature_predictions.csv")
    print(f"Saved {bundle['version']} ({BUNDLE.stat().st_size:,} bytes).")


def check_bundle_schema(bundle):
    if bundle.get("temperature_unit") != "F":
        raise ValueError("Load a native Fahrenheit model bundle or retrain with train.py.")
    if bundle.get("weather_labels") != list(WEATHER):
        raise ValueError(f"Load a model trained on {', '.join(WEATHER)} or retrain with train.py.")


def load_bundle(path: Path = BUNDLE):
    # Only load a local, trusted training artifact or the pinned project release.
    bundle = joblib.load(path)
    check_bundle_schema(bundle)
    if bundle["sklearn_version"] != sklearn.__version__:
        raise ValueError(f"Model requires scikit-learn {bundle['sklearn_version']}; "
                         f"this runtime has {sklearn.__version__}.")
    return bundle


def forecast(bundle, features_dataframe: pd.DataFrame, lead_days: int, family: str | None = None) -> pd.DataFrame:
    """Use the validation winners by default, or the named baseline or advanced family."""
    check_bundle_schema(bundle)
    data = horizon_frame(features_dataframe, lead_days)
    meta = bundle["metadata"][lead_days]
    trained_through = max(meta[t]["train_last_target"] for t in TARGETS)
    if (data.issue_date <= trained_through).any():
        raise ValueError(f"This model uses labels through {trained_through}; select a later issue date.")
    X = feature_matrix(data, meta["temperature"]["features"])
    if family is None:
        models = bundle["models"][lead_days]
    else:
        if family not in FAMILY_CANDIDATES:
            raise ValueError(f"Unknown model family: {family}. Choose baseline or advanced.")
        if family not in bundle.get("family_candidates", {}):
            raise ValueError("This bundle contains only the selected models. Retrain to compare families.")
        models = {task: bundle["candidate_models"][lead_days][name]
                  for task, name in bundle["family_candidates"][family].items()}
    classifier = models["weather"]
    if sorted(classifier.classes_) != sorted(WEATHER):
        raise ValueError("Classifier classes disagree with the model bundle's weather labels.")
    result = data[["issue_date", "target_date", "last_observation_utc"]].copy()
    result["lead_days"], result["model_version"] = lead_days, bundle["version"]
    if data.empty:
        for col in ["temp_f", "weather", *[f"p_{x}" for x in WEATHER]]:
            result[col] = pd.Series(dtype="object" if col == "weather" else "float64")
        return result
    result["temp_f"] = models["temperature"].predict(X)
    probability = pd.DataFrame(classifier.predict_proba(X), columns=classifier.classes_)
    result["weather"] = probability.idxmax(axis=1)
    for category in WEATHER:
        result[f"p_{category}"] = probability[category]
    if (not np.isfinite(result["temp_f"]).all() or not probability.ge(0).all().all()
            or not np.allclose(probability.to_numpy().sum(axis=1), 1)):
        raise ValueError("Invalid numeric forecast.")
    return result
