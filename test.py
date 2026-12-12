import argparse
from datetime import date
from itertools import product

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from preprocess import (
    ROOT,
    WEATHER,
    load_tables,
    prepare_inputs,
    write_csv,
    write_json,
)

OUTPUT = ROOT / "output"
MODEL_PATH = OUTPUT / "models/model.joblib"
VALIDATION_YEARS = (2023, 2024, 2025)
HOLDOUT_START = "2026-01-01"
TARGETS = {"temperature": "temp_f", "weather": "weather"}
FAMILY_CANDIDATES = {
    "baseline": {"temperature": "linear_regression", "weather": "logistic_regression"},
    "advanced": {"temperature": "random_forest_regression", "weather": "random_forest_classifier"},
}
HOLDOUT_END = "2026-11-29"
FAMILIES = {"L": "baseline", "R": "advanced"}
TASKS = {"temperature": "mae_f", "weather": "macro_f1"}
PROBABILITIES = [f"p_{label}" for label in WEATHER]


def load_model(path=MODEL_PATH):
    model = joblib.load(path)
    if model.get("temperature_unit") != "F" or model.get("weather_labels") != list(WEATHER):
        raise ValueError(f"Load a Fahrenheit model trained on {', '.join(WEATHER)} or retrain with train.py.")
    if model["sklearn_version"] != sklearn.__version__:
        raise ValueError(
            f"Model requires scikit-learn {model['sklearn_version']}; this runtime has {sklearn.__version__}."
        )
    return model


def predict(model, dated_features, numeric_features, lead_days, family=None):
    metadata = model["metadata"][lead_days]
    last_training_date = max(metadata[task]["train_last_target"] for task in TARGETS)
    if dated_features.issue_date.le(last_training_date).any():
        raise ValueError(f"This model uses labels through {last_training_date}; select a later issue date.")
    models = model["models"][lead_days]
    if family is not None:
        if family not in FAMILY_CANDIDATES:
            raise ValueError(f"Unknown model family: {family}. Choose baseline or advanced.")
        if family not in model.get("family_candidates", {}):
            raise ValueError("The saved model contains only the selected estimators. Retrain to compare both families.")
        models = {
            task: model["candidate_models"][lead_days][name]
            for task, name in model["family_candidates"][family].items()
        }

    classifier = models["weather"]
    if sorted(classifier.classes_) != sorted(WEATHER):
        raise ValueError("Classifier classes disagree with the saved weather labels.")
    result = dated_features[["issue_date", "target_date", "last_observation_utc"]].assign(
        lead_days=lead_days, model_version=model["version"]
    )
    if dated_features.empty:
        return result.assign(
            temp_f=np.nan,
            weather=pd.Series(dtype=object),
            **{f"p_{w}": np.nan for w in WEATHER},
        )

    probabilities = pd.DataFrame(classifier.predict_proba(numeric_features), columns=classifier.classes_)
    result = result.assign(
        temp_f=models["temperature"].predict(numeric_features),
        weather=probabilities.idxmax(axis=1),
    )
    if not (
        np.isfinite(result.temp_f).all()
        and probabilities.ge(0).all().all()
        and np.allclose(probabilities.to_numpy().sum(axis=1), 1)
    ):
        raise ValueError("Invalid numeric forecast.")
    return result.join(probabilities[list(WEATHER)].add_prefix("p_"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the Champaign models or issue a new forecast.")
    parser.add_argument("--predict", action="store_true", help="Forecast instead of evaluating the test set.")
    parser.add_argument(
        "--issue-date",
        type=date.fromisoformat,
        help="Forecast issue date. Defaults to the latest prepared date.",
    )
    parser.add_argument("--lead", type=int, choices=(1, 2), help="Forecast lead in days. Defaults to 1.")
    args = parser.parse_args()

    if args.predict:
        try:
            features, _ = load_tables(include_actuals=False)
            if args.issue_date is not None:
                features = features.loc[features.issue_date.eq(args.issue_date.isoformat())]
            if features.empty:
                parser.error("No prepared features for the requested date. Run preprocess.py or choose another date.")
            model = load_model()
            lead = args.lead or 1
            columns = model["metadata"][lead]["temperature"]["features"]
            dated_features, numeric_features = prepare_inputs(features.tail(1), lead, columns)
            result = predict(model, dated_features, numeric_features, lead)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))

        print(result.to_csv(index=False).replace("\r\n", "\n"), end="")
        raise SystemExit(0)

    if args.issue_date is not None or args.lead is not None:
        parser.error("--issue-date and --lead require --predict.")

    from plot import plot_charts

    features, actuals = load_tables()
    model = load_model()

    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    with (ROOT / "config.toml").open("rb") as handle:
        goals = tomllib.load(handle)["evaluation"]
    goal, f1_target = float(goals["temperature_mae_target_f"]), float(goals["weather_macro_f1_target"])
    if not np.isfinite(goal) or goal <= 0 or not 0 <= f1_target <= 1:
        raise ValueError("Expected a positive MAE goal and an F1 goal between zero and one.")

    metrics = OUTPUT / "metrics"
    summary = dict(
        model_version=model["version"],
        period=[HOLDOUT_START, HOLDOUT_END],
        temperature_mae_target_f=goal,
        weather_macro_f1_target=f1_target,
        main_lead_days=1,
        weather_labels=list(WEATHER),
        horizons={},
    )
    forecasts = []

    for lead in (1, 2):
        dates = pd.date_range(HOLDOUT_START, HOLDOUT_END)
        keys = ["target_date", "issue_date"]
        frame = pd.DataFrame(
            dict(
                target_date=dates.strftime("%Y-%m-%d"),
                issue_date=(dates - pd.Timedelta(days=lead)).strftime("%Y-%m-%d"),
            )
        )
        inputs = features.loc[features.issue_date.isin(frame.issue_date)]
        frame = frame.merge(
            inputs[["issue_date", "last_observation_utc"]],
            on="issue_date",
            how="left",
            validate="one_to_one",
        )

        columns = model["metadata"][lead]["temperature"]["features"]
        dated_features, numeric_features = prepare_inputs(inputs, lead, columns)
        for family in FAMILIES.values():
            predictions = predict(
                model, dated_features, numeric_features, lead, family
            ).set_index(keys)
            fields = predictions[["temp_f", "weather", *PROBABILITIES]].add_prefix(f"{family}_")
            frame = frame.merge(fields, left_on=keys, right_index=True, how="left", validate="one_to_one")

        truth = actuals.rename(columns={"temp_f": "actual_temp_f", "weather": "actual_weather"})
        frame = frame.merge(truth, on="target_date", how="left", validate="one_to_one").assign(
            lead_days=lead, model_version=model["version"]
        )

        for task, result_columns in (("temperature", ["temp_f"]), ("weather", ["weather", *PROBABILITIES])):
            chosen = model["metadata"][lead][task]["candidate"]
            family = next(key for key, names in model["family_candidates"].items() if names[task] == chosen)
            for column in result_columns:
                frame[column] = frame[f"{family}_{column}"]

        frame["temperature_pair"] = np.isfinite(
            frame[["actual_temp_f", "baseline_temp_f", "advanced_temp_f"]]
        ).all(axis=1)
        frame["weather_pair"] = (
            frame[["actual_weather", "baseline_weather", "advanced_weather"]]
            .isin(WEATHER)
            .all(axis=1)
        )

        temperature_days = frame.loc[frame.temperature_pair]
        weather_days = frame.loc[frame.weather_pair]
        if temperature_days.empty or weather_days.empty:
            raise ValueError("Both tasks need paired holdout observations and predictions.")

        report = dict(
            model_version=model["version"],
            lead_days=lead,
            start_date=HOLDOUT_START,
            end_date=HOLDOUT_END,
            candidate_days=len(frame),
            temperature_days=len(temperature_days),
            weather_days=len(weather_days),
            weather_labels=list(WEATHER),
            temperature_unit="F",
            operational_mae_goal_f=goal if lead == 1 else None,
            validation_years=list(VALIDATION_YEARS),
        )
        for family in FAMILIES.values():
            models = model["family_candidates"][family]
            errors = temperature_days[f"{family}_temp_f"] - temperature_days.actual_temp_f
            true, predicted = weather_days.actual_weather, weather_days[f"{family}_weather"]
            precision, recall, f1, support = precision_recall_fscore_support(
                true, predicted, labels=WEATHER, zero_division=0
            )
            report[family] = dict(
                temperature_model=models["temperature"],
                weather_model=models["weather"],
                mae_f=float(errors.abs().mean()),
                rmse_f=float(np.sqrt((errors**2).mean())),
                macro_f1=float(f1.mean()),
                accuracy=float(true.eq(predicted).mean()),
                classes=pd.DataFrame(
                    dict(weather=WEATHER, precision=precision, recall=recall, f1=f1, support=support)
                ).to_dict("records"),
                confusion_labels=list(WEATHER),
                confusion_matrix=confusion_matrix(true, predicted, labels=WEATHER).tolist(),
            )

        results = {}
        for task, metric in TASKS.items():
            metadata = model["metadata"][lead][task]
            models = {letter: report[family][task + "_model"] for letter, family in FAMILIES.items()}
            validation = {letter: metadata["validation_mean_by_candidate"][name] for letter, name in models.items()}
            holdout = {letter: report[family][metric] for letter, family in FAMILIES.items()}
            choose = min if task == "temperature" else max
            winner = next(letter for letter, name in models.items() if name == metadata["candidate"])
            if validation[winner] != choose(validation.values()):
                raise ValueError(f"Saved {task} selection disagrees with the validation scores.")
            best = choose(holdout.values())
            winners = [letter for letter, value in holdout.items() if value == best]
            results[task] = dict(
                metric=metric,
                models=models,
                validation=validation,
                holdout=holdout,
                validation_winner=winner,
                holdout_winner=winners[0],
                holdout_winners=winners,
            )

        report["task_results"] = results
        for field, winner_key in (("validation_selected", "validation_winner"), ("holdout_best", "holdout_winner")):
            report[field] = "".join(results[task][winner_key] for task in TASKS)
        report["holdout_best_combinations"] = [
            "".join(pair) for pair in product(*(results[t]["holdout_winners"] for t in TASKS))
        ]

        report["combinations"] = {}
        for temperature_code, weather_code in product(FAMILIES, repeat=2):
            reg, cls = report[FAMILIES[temperature_code]], report[FAMILIES[weather_code]]
            report["combinations"][temperature_code + weather_code] = dict(
                temperature_model=reg["temperature_model"],
                weather_model=cls["weather_model"],
                mae_f=reg["mae_f"],
                rmse_f=reg["rmse_f"],
                macro_f1=cls["macro_f1"],
                accuracy=cls["accuracy"],
                temperature_prediction_column=f"{FAMILIES[temperature_code]}_temp_f",
                weather_prediction_column=f"{FAMILIES[weather_code]}_weather",
            )

        met = {family: report[family]["mae_f"] < goal for family in FAMILIES.values()}
        report["proposal_temperature_target"] = (
            dict(threshold_f=goal, operator="<", met_by_family=met) if lead == 1 else None
        )

        forecasts.append(frame)
        temperature_code, weather_code = report["validation_selected"]
        reg, cls = report[FAMILIES[temperature_code]], report[FAMILIES[weather_code]]
        summary["horizons"][str(lead)] = dict(
            candidate_days=len(frame),
            proposal_comparison=report,
            temperature=dict(n=report["temperature_days"], mae_f=reg["mae_f"], rmse_f=reg["rmse_f"]),
            weather=dict(
                n=report["weather_days"],
                **{
                    key: cls[key]
                    for key in ("macro_f1", "accuracy", "classes", "confusion_labels", "confusion_matrix")
                },
            ),
            unscored_temperature_days=len(frame) - report["temperature_days"],
            unscored_weather_days=len(frame) - report["weather_days"],
            temperature_reaches_target=reg["mae_f"] < goal if lead == 1 else None,
            weather_reaches_target=cls["macro_f1"] >= f1_target,
        )

        print(
            f"+{lead} day | validation selection {temperature_code}{weather_code} | "
            f"held-out best {', '.join(report['holdout_best_combinations'])}"
        )
        for pair, scores in report["combinations"].items():
            print(
                f"  {pair} | MAE {scores['mae_f']:.3f} F | "
                f"RMSE {scores['rmse_f']:.3f} F | macro F1 {scores['macro_f1']:.3f}"
            )
        if lead == 1:
            write_json(report, metrics / "proposal_comparison.json")

    predictions_path = OUTPUT / "predictions/test_predictions.csv"
    write_csv(pd.concat(forecasts, ignore_index=True), predictions_path)
    write_json(summary, metrics / "test_summary.json")
    plot_charts(predictions_path, OUTPUT / "figures", split="test", goal_f=goal)
