"""Build the static Champaign forecast site for GitHub Pages."""
import argparse
from html import escape
import json
import os
from pathlib import Path
import re
from shutil import copy2
from string import Template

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


def configured_path(name, default):
    return Path(os.environ.get(name, ROOT / default)).resolve()


def chart_section(figures_dir, heading, labels):
    charts = []
    for filename, title in labels.items():
        if not (figures_dir / filename).is_file():
            continue
        url = f"./figures/{filename}?v={ASSET_VERSION}"
        units = ""
        alternate = CELSIUS_FIGURES.get(filename)
        if alternate and (figures_dir / alternate).is_file():
            units = f' data-figure-f="{url}" data-figure-c="./figures/{alternate}?v={ASSET_VERSION}"'
        title = escape(title)
        charts.append(
            f'<a href="{url}"{units} target="_blank" rel="noopener">'
            f'<img src="{url}" alt="{title}" loading="lazy"><span>{title}</span></a>'
        )
    if not charts:
        return ""
    count = len(charts)
    return (
        f'<details class="figures"><summary>{escape(heading)} '
        f'<span>{count} {"chart" if count == 1 else "charts"}</span></summary>'
        f'<div class="chart-grid">{"".join(charts)}</div></details>'
    )


def render_page(figures_dir):
    template = Template((ROOT / "templates/index.html").read_text(encoding="utf-8"))
    return template.substitute(
        asset_version=ASSET_VERSION,
        comparison_charts=chart_section(figures_dir, "Baseline and advanced comparison charts", COMPARISON_FIGURES),
        evaluation_charts=chart_section(figures_dir, "Additional evaluation charts", FIGURE_LABELS),
    )


def export_site(target, *, data_dir=None, figures_dir=None):
    data_dir = Path(data_dir) if data_dir is not None else configured_path("CMI_WEB_DATA_DIR", "output/predictions/web")
    figures_dir = Path(figures_dir) if figures_dir is not None else configured_path("CMI_FIGURES_DIR", "output/figures")
    target = Path(target)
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
        if (figures_dir / primary).is_file() and not (figures_dir / alternate).is_file():
            raise FileNotFoundError(figures_dir / alternate)
    html = render_page(figures_dir)
    for subdir in ("static", "data", "figures"):
        (target / subdir).mkdir(parents=True, exist_ok=True)
    for source in (ROOT / "static").iterdir():
        if source.is_file():
            copy2(source, target / "static" / source.name)
    for source in figures_dir.glob("*.png"):
        copy2(source, target / "figures" / source.name)
    for source in snapshots + [data_dir / "index.json"]:
        copy2(source, target / "data" / source.name)
    (target / "index.html").write_text(html, encoding="utf-8")
    (target / ".nojekyll").touch()
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["export"], nargs="?", default="export")
    parser.parse_args()
    print(export_site(configured_path("CMI_SITE_DIR", "output/site")))
