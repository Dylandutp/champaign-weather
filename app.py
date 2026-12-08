"""Serve the weather site locally or export the same interface to GitHub Pages."""
import argparse
import json
import os
from pathlib import Path
import re
from shutil import copy2

from flask import Flask, render_template, send_from_directory

ROOT = Path(__file__).resolve().parent
WEATHER_CLASSES = ("dry", "rainy", "snowy")
ASSET_VERSION = "-".join(WEATHER_CLASSES)
FIGURE_LABELS = {
    "temperature_timeseries.png": "Predicted and observed daily mean temperature",
    "temperature_mae.png": "Mean absolute error for the model, persistence and NWS",
    "weather_confusion_matrix.png": "Confusion matrix for dry, rainy and snowy days",
    "weather_class_scores.png": "Precision, recall and F1 by weather category",
}
COMPARISON_FIGURES = {
    "proposal_temperature.png": "Temperature MAE and RMSE by model family",
    "proposal_weather.png": "Macro-F1 and F1 for dry, rainy and snowy days",
}
CELSIUS_FIGURES = {
    "temperature_timeseries.png": "temperature_timeseries_c.png",
    "temperature_mae.png": "temperature_mae_c.png",
    "proposal_temperature.png": "proposal_temperature_c.png",
}

MODEL_FAMILIES = {
    "baseline": ("Baseline", "Linear Regression", "Logistic Regression"),
    "advanced": ("Advanced", "Random Forest Regressor", "Random Forest Classifier"),
}


def configured_path(name, default):
    return Path(os.environ.get(name, ROOT / default)).resolve()


def create_app(*, data_dir=None, figures_dir=None):
    app = Flask(__name__)
    app.config["WEB_DATA"] = Path(data_dir) if data_dir else configured_path(
        "CMI_WEB_DATA_DIR", "output/predictions/web"
    )
    app.config["FIGURES"] = Path(figures_dir) if figures_dir else configured_path(
        "CMI_FIGURES_DIR", "output/figures"
    )

    @app.get("/")
    def home():
        def available_figures(labels):
            return [(name, title, CELSIUS_FIGURES.get(name)) for name, title in labels.items()
                    if (app.config["FIGURES"] / name).is_file()]
        return render_template(
            "index.html",
            asset_version=ASSET_VERSION,
            families=MODEL_FAMILIES,
            figures=available_figures(FIGURE_LABELS),
            comparison_figures=available_figures(COMPARISON_FIGURES),
        )

    @app.get("/data/<name>")
    def observations(name):
        return send_from_directory(app.config["WEB_DATA"], name, max_age=0)

    @app.get("/figures/<name>")
    def figures(name):
        return send_from_directory(app.config["FIGURES"], name)

    return app


def export_site(app, target):
    data_dir = app.config["WEB_DATA"]
    index = json.loads((data_dir / "index.json").read_text(encoding="utf-8"))
    classes = index.get("weather_classes")
    if not isinstance(classes, list) or len(classes) != len(WEATHER_CLASSES) or not all(
        label in classes for label in WEATHER_CLASSES
    ):
        raise ValueError("Export requires a dry, rainy and snowy weather archive.")
    months = index["months"]
    if not isinstance(months, list) or not all(
        isinstance(m, str) and re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", m) for m in months
    ):
        raise ValueError("index.json must contain a list of YYYY-MM months")
    snapshots = [data_dir / f"{month}.json" for month in months]
    for source in snapshots:
        records = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(records.get("days"), dict):
            raise ValueError(f"{source.name} is missing its days dictionary")

    for primary, alternate in CELSIUS_FIGURES.items():
        if (app.config["FIGURES"] / primary).is_file() and not (app.config["FIGURES"] / alternate).is_file():
            raise FileNotFoundError(app.config["FIGURES"] / alternate)
    for subdir in ("static", "data", "figures"):
        (target / subdir).mkdir(parents=True, exist_ok=True)
    for source in Path(app.static_folder).iterdir():
        if source.is_file():
            copy2(source, target / "static" / source.name)
    for source in app.config["FIGURES"].glob("*.png"):
        copy2(source, target / "figures" / source.name)
    for source in snapshots + [data_dir / "index.json"]:
        copy2(source, target / "data" / source.name)
    with app.test_client() as client:
        response = client.get("/")
        if response.status_code != 200:
            raise RuntimeError(f"Template render failed: {response.status_code}")
        (target / "index.html").write_bytes(response.data)
    (target / ".nojekyll").touch()
    return target


app = create_app()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serve", "export"], nargs="?", default="serve")
    args = parser.parse_args()
    if args.command == "export":
        print(export_site(app, configured_path("CMI_SITE_DIR", "output/site")))
    else:
        app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")))
