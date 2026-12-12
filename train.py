import hashlib
from io import BytesIO
from pathlib import Path
import platform

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import preprocess
import test
from plot import plot_charts
from preprocess import (
    WEATHER,
    ZONE,
    load_tables,
    prepare_inputs,
    atomic_write,
    write_csv,
    write_json,
)
from test import MODEL_PATH, FAMILY_CANDIDATES, HOLDOUT_START, OUTPUT, TARGETS, VALIDATION_YEARS

KEY_FIELDS = {"issue_date", "last_observation_utc"}
SEED = 441


if __name__ == "__main__":
    features, actuals = load_tables()
    model = dict(
        station="CMI",
        timezone=ZONE,
        temperature_unit="F",
        weather_labels=list(WEATHER),
        sklearn_version=sklearn.__version__,
        family_candidates=FAMILY_CANDIDATES,
        candidate_models={},
        models={},
        metadata={},
    )
    scores, validation_predictions = [], []

    digest = hashlib.sha256()
    for source in (Path(__file__), Path(preprocess.__file__), Path(test.__file__)):
        digest.update(source.read_text(encoding="utf-8").encode("utf-8"))
    digest.update(sklearn.__version__.encode())
    columns = sorted(set(features) - KEY_FIELDS) + ["target_season_sin", "target_season_cos"]

    forest = dict(
        n_estimators=100,
        max_depth=14,
        min_samples_leaf=5,
        max_features=0.45,
        random_state=SEED,
        n_jobs=4,
    )

    for lead in (1, 2):
        dated_features, numeric_features = prepare_inputs(features, lead, columns)
        data = dated_features.merge(actuals, on="target_date", how="left", validate="one_to_one")
        first_issue = (pd.Timestamp(HOLDOUT_START) - pd.Timedelta(days=lead)).strftime("%Y-%m-%d")
        development = data.loc[data.target_date.ge("2006-01-01") & data.target_date.lt(first_issue)]
        snapshot = development[["issue_date", "target_date", *columns, *TARGETS.values()]]
        digest.update(pd.util.hash_pandas_object(snapshot, index=False).values.tobytes())
        fitted, selected, metadata = {}, {}, {}

        for task, target in TARGETS.items():
            print(f"Validating +{lead} day {task} models", flush=True)
            labeled = development.dropna(subset=[target])
            linear_steps = [("scale", StandardScaler())]

            if task == "temperature":
                linear_steps.extend(
                    [
                        ("rank_reduction", PCA(n_components=1 - 1e-12, svd_solver="full")),
                        ("model", LinearRegression()),
                    ]
                )
                advanced = RandomForestRegressor(**forest)
            else:
                linear_steps.append(
                    (
                        "model",
                        LogisticRegression(
                            C=0.3, class_weight="balanced", max_iter=1500, random_state=SEED
                        ),
                    )
                )
                advanced = RandomForestClassifier(class_weight="balanced_subsample", **forest)
            candidate_pipelines = {
                FAMILY_CANDIDATES[family][task]: Pipeline(
                    [("impute", SimpleImputer(strategy="median", add_indicator=True)), *steps]
                )
                for family, steps in [("baseline", linear_steps), ("advanced", [("model", advanced)])]
            }

            rows, predictions = [], []
            for year in (*VALIDATION_YEARS, None):
                if year is None:
                    fit_rows = labeled
                else:
                    first = f"{year}-01-01"
                    first_issue = (pd.Timestamp(first) - pd.Timedelta(days=lead)).strftime("%Y-%m-%d")
                    fit_rows = labeled.loc[labeled.target_date.lt(first_issue)]
                    valid = labeled.loc[labeled.target_date.between(first, f"{year}-12-31")]
                    if valid.empty:
                        raise ValueError(f"No validation labels for {task}, {year}.")

                if fit_rows.empty or (task == "weather" and set(fit_rows[target]) != set(WEATHER)):
                    raise ValueError(f"Insufficient training examples for {task}: {len(fit_rows)} rows.")

                for name, pipeline in candidate_pipelines.items():
                    with threadpool_limits(limits=1, user_api="blas"):
                        estimator = clone(pipeline).fit(
                            numeric_features.loc[fit_rows.index], fit_rows[target]
                        )
                    if year is None:
                        fitted[name] = estimator
                        continue

                    forecast_values = estimator.predict(numeric_features.loc[valid.index])
                    if task == "temperature":
                        metric, value = "MAE_F", mean_absolute_error(valid[target], forecast_values)
                        records = valid[["issue_date", "target_date", "temp_f", "temp_mean_lag1"]]
                        predictions.append(
                            records.assign(prediction_f=forecast_values, candidate=name, lead_days=lead)
                        )
                    else:
                        metric, value = "macro_F1", f1_score(
                            valid[target], forecast_values, labels=WEATHER, average="macro", zero_division=0
                        )

                    rows.append(
                        dict(
                            lead_days=lead,
                            task=task,
                            candidate=name,
                            validation_year=year,
                            metric=metric,
                            score=value,
                            train_n=len(fit_rows),
                            valid_n=len(valid),
                            last_train_target=fit_rows.target_date.max(),
                            last_valid_target=valid.target_date.max(),
                        )
                    )

            rows = pd.DataFrame(rows)
            means = rows.groupby("candidate", sort=False).score.mean()
            winner = means.idxmin() if task == "temperature" else means.idxmax()
            scores.append(rows.assign(selected=rows.candidate.eq(winner)))

            selected[task] = fitted[winner]
            metadata[task] = dict(
                candidate=winner,
                features=columns,
                n_train=len(labeled),
                validation_mean=means[winner],
                train_first_target=labeled.target_date.min(),
                train_last_target=labeled.target_date.max(),
                validation_mean_by_candidate=means.to_dict(),
            )

            if predictions:
                validation_predictions.append(pd.concat(predictions).loc[lambda r: r.candidate.eq(winner)])
            else:
                metadata[task]["majority"] = labeled[target].value_counts().idxmax()

        model["candidate_models"][lead], model["models"][lead], model["metadata"][lead] = (
            fitted, selected, metadata
        )

    model["version"] = "cmi-f-" + digest.hexdigest()[:16]

    with BytesIO() as buffer:
        joblib.dump(model, buffer, compress=3)
        atomic_write(MODEL_PATH, buffer.getvalue())

    meta = {key: value for key, value in model.items() if key not in {"models", "candidate_models"}}
    meta.update(
        python_version=platform.python_version(), validation_years=list(VALIDATION_YEARS), random_seed=SEED
    )
    write_json(meta, MODEL_PATH.with_name("metadata.json"))

    metrics = OUTPUT / "metrics"
    scores_path = metrics / "validation.csv"
    write_csv(pd.concat(scores, ignore_index=True).assign(model_version=model["version"]), scores_path)
    write_csv(
        pd.concat(validation_predictions, ignore_index=True).assign(model_version=model["version"]),
        metrics / "validation_temperature_predictions.csv",
    )
    plot_charts(scores_path, OUTPUT / "figures", split="val")
    print(f"Saved {model['version']} ({MODEL_PATH.stat().st_size:,} bytes).")
