import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score

matplotlib.use("Agg")

import matplotlib.dates as dates
import matplotlib.pyplot as plt

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent
WEATHER = ("dry", "rainy", "snowy")
MODELS = ("baseline", "advanced")
REGRESSORS = ("Linear regression", "Random forest regressor")
CLASSIFIERS = ("Linear classifier (logistic regression)", "Random forest classifier")
COLORS = ("#136d83", "#b65b36")
TEST_CSV = ROOT / "output/predictions/test_predictions.csv"
VAL_CSV = ROOT / "output/metrics/validation.csv"


def save_chart(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_bars(table, title, ylabel, fmt="%.2f"):
    ax = table.plot.bar(
        rot=0, figsize=(8, 4), width=0.7, color=COLORS, title=title, ylabel=ylabel
    )
    for container in ax.containers:
        ax.bar_label(container, fmt=fmt, padding=3, fontsize=9)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    return ax


def plot_charts(csv_path, directory, *, split, goal_f=None):
    if split not in ("val", "test"):
        raise ValueError(f"Unknown chart split: {split!r}.")

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 160,
        }
    )

    if split == "val":
        validation_scores = pd.read_csv(
            csv_path, usecols=["lead_days", "metric", "candidate", "validation_year", "score"]
        )
        next_day_scores = validation_scores.loc[validation_scores.lead_days.eq(1)]

        charts = (
            (
                "MAE_F",
                ("linear_regression", "random_forest_regression"),
                REGRESSORS,
                "val_temperature_mae",
                "Validation · Next-day temperature",
                (("MAE (°F)", "", 1), ("MAE (°C)", "_c", 5 / 9)),
            ),
            (
                "macro_F1",
                ("logistic_regression", "random_forest_classifier"),
                CLASSIFIERS,
                "val_weather_macro_f1",
                "Validation · Next-day weather",
                (("Macro-F1", "", 1),),
            ),
        )

        for metric, candidates, labels, stem, title, units in charts:
            table = next_day_scores.loc[next_day_scores.metric.eq(metric)].pivot(
                index="validation_year", columns="candidate", values="score"
            )
            table = table.reindex(columns=list(candidates))
            if table.empty or not np.isfinite(table.to_numpy()).all():
                raise ValueError(f"Both models need next-day validation scores for {metric} in each year.")
            table = table.rename(index=str).set_axis(labels, axis=1)
            table.loc["Mean"] = table.mean()

            for ylabel, suffix, scale in units:
                displayed = table * scale
                limit = 1.05 if metric == "macro_F1" else max(0.1, 1.18 * displayed.max().max())
                ax = plot_bars(displayed, title, ylabel, fmt="%.3f")
                ax.set(xlabel="", ylim=(0, limit))
                save_chart(ax.figure, directory / f"{stem}{suffix}.png")
        return

    if goal_f is None:
        with (ROOT / "config.toml").open("rb") as handle:
            goal_f = float(tomllib.load(handle)["evaluation"]["temperature_mae_target_f"])
    if not np.isfinite(goal_f) or goal_f <= 0:
        raise ValueError("Expected a positive temperature MAE goal.")

    temp_columns = [f"{model}_temp_f" for model in MODELS]
    weather_columns = [f"{model}_weather" for model in MODELS]
    columns = [
        "target_date",
        "lead_days",
        "temperature_pair",
        "weather_pair",
        "actual_temp_f",
        "actual_weather",
        *temp_columns,
        *weather_columns,
    ]
    frame = pd.read_csv(
        csv_path,
        usecols=columns,
        parse_dates=["target_date"],
        dtype={"temperature_pair": bool, "weather_pair": bool},
    )
    frame = frame.loc[frame.lead_days.eq(1)].sort_values("target_date")
    temp = frame.loc[frame.temperature_pair]
    weather = frame.loc[frame.weather_pair]
    if temp.empty or weather.empty:
        raise ValueError("Both tasks need paired next-day test observations and predictions.")

    errors = temp[temp_columns].sub(temp.actual_temp_f, axis=0)
    temperature_scores = pd.DataFrame(
        [errors.abs().mean(), np.sqrt(errors.pow(2).mean())], index=["MAE", "RMSE"]
    ).set_axis(REGRESSORS, axis=1)
    series = frame.set_index("target_date")[["actual_temp_f", *temp_columns]]
    series = series.set_axis(["Observed", *REGRESSORS], axis=1)

    f1_by_model = [
        f1_score(weather.actual_weather, weather[column], labels=WEATHER, average=None, zero_division=0)
        for column in weather_columns
    ]
    class_scores = pd.DataFrame(
        {name: [scores.mean(), *scores] for name, scores in zip(CLASSIFIERS, f1_by_model)},
        index=["Macro F1", *map(str.title, WEATHER)],
    )
    matrices = [
        confusion_matrix(weather.actual_weather, weather[column], labels=WEATHER)
        for column in weather_columns
    ]

    for unit, suffix, scale, offset in (("F", "", 1, 0), ("C", "_c", 5 / 9, 32)):
        goal = goal_f * scale
        scores = temperature_scores * scale
        ax = plot_bars(scores, f"Next-day temperature · {len(temp)} paired days", f"Error (°{unit})")
        ax.hlines(goal, -0.4, 0.4, colors="#7e4967", linestyles="--")
        ax.annotate(
            f"MAE goal < {goal:.2f} °{unit}",
            (0, goal),
            xytext=(0, 5),
            textcoords="offset points",
            fontsize=9,
            color="#7e4967",
            ha="center",
        )
        ax.set_ylim(0, 1.25 * max(goal, scores.max().max()))
        save_chart(ax.figure, directory / f"test_proposal_temperature{suffix}.png")

        ax = ((series - offset) * scale).plot(
            figsize=(10, 4),
            linewidth=1,
            color=["#263746", *COLORS],
            x_compat=True,
            title="Observed and predicted next-day mean temperature",
            ylabel=f"Daily mean (°{unit})",
            xlabel="",
        )
        ax.xaxis.set(major_locator=dates.MonthLocator(), major_formatter=dates.DateFormatter("%b"))
        ax.legend(frameon=False, ncol=3)
        ax.grid(axis="y", alpha=0.18)
        save_chart(ax.figure, directory / f"test_temperature_timeseries{suffix}.png")

    ax = plot_bars(class_scores, f"Next-day weather · {len(weather)} paired days", "F1 score")
    ax.set_ylim(0, 1.05)
    save_chart(ax.figure, directory / "test_proposal_weather.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    max_days = max(matrix.max() for matrix in matrices)
    for ax, name, matrix in zip(axes, CLASSIFIERS, matrices):
        display = ConfusionMatrixDisplay(matrix, display_labels=[w.title() for w in WEATHER])
        display.plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d", im_kw={"vmin": 0, "vmax": max_days}
        )
        for label, count in zip(display.text_.flat, matrix.flat):
            label.set_color("white" if count >= 0.65 * max_days else "#142a35")
        ax.set(title=name.replace(" (", "\n("), xlabel="Forecast", ylabel="Observed")
    fig.suptitle(f"Next-day weather · {len(weather)} observed days per model")
    save_chart(fig, directory / "test_weather_confusion_matrix.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate next-day validation or test charts from a CSV."
    )
    parser.add_argument(
        "csv", nargs="?", type=Path, help="Override the CSV path for the selected split."
    )
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/figures")
    args = parser.parse_args()
    csv_path = args.csv or (VAL_CSV if args.split == "val" else TEST_CSV)
    plot_charts(csv_path, args.output_dir, split=args.split)
