import argparse
import json
import os
from pathlib import Path
import re
from shutil import copy2
from string import Template

WEB_ROOT = Path(__file__).resolve().parent
ROOT = WEB_ROOT.parent
WEATHER_CLASSES = ("dry", "rainy", "snowy")
ASSET_VERSION = "dry-rainy-snowy-pairs-v4"


def public_fields(record):
    for field in ("model_version", "previous_comparisons", "station", "station_name"):
        record.pop(field, None)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the static Champaign forecast site for GitHub Pages.")
    parser.add_argument("command", choices=["export"], nargs="?", default="export")
    parser.parse_args()

    target = Path(os.environ.get("CMI_SITE_DIR", ROOT / "output/site")).resolve()
    data_dir = Path(os.environ.get("CMI_WEB_DATA_DIR", ROOT / "output/predictions/web")).resolve()
    if (target / "data").resolve() == data_dir:
        raise ValueError("The public data directory must be separate from the forecast archive.")
    index = json.loads((data_dir / "index.json").read_text(encoding="utf-8"), object_hook=public_fields)
    legacy = index.pop("comparison_metrics", None)
    if legacy and "validation_selected" not in index:
        index["validation_selected"] = legacy.get("validation_selected")
    classes = index.get("weather_classes")
    if (
        not isinstance(classes, list)
        or len(classes) != len(WEATHER_CLASSES)
        or any(label not in classes for label in WEATHER_CLASSES)
    ):
        raise ValueError("Export requires a dry, rainy and snowy weather archive.")
    months = index["months"]
    if not isinstance(months, list) or not all(
        isinstance(m, str) and re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", m) for m in months
    ):
        raise ValueError("index.json must contain a list of YYYY-MM months")
    files = {"index.json": index}
    for month in months:
        source = data_dir / f"{month}.json"
        data = json.loads(source.read_text(encoding="utf-8"), object_hook=public_fields)
        if not isinstance(data.get("days"), dict):
            raise ValueError(f"{source.name} is missing its days dictionary")
        files[source.name] = data

    html = Template((WEB_ROOT / "templates/index.html").read_text(encoding="utf-8")).substitute(
        asset_version=ASSET_VERSION
    )

    (target / "static").mkdir(parents=True, exist_ok=True)
    (target / "data").mkdir(parents=True, exist_ok=True)
    for source in (WEB_ROOT / "static").iterdir():
        if source.is_file():
            copy2(source, target / "static" / source.name)
    for name, data in files.items():
        (target / "data" / name).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")

    charts = target / "figures"
    if (target / ".nojekyll").exists() and charts.resolve() == charts and charts != ROOT / "output/figures":
        for stem in (
            "test_proposal_temperature", "test_proposal_temperature_c", "test_proposal_weather",
            "test_temperature_timeseries", "test_temperature_timeseries_c", "test_weather_confusion_matrix",
        ):
            (charts / f"{stem}.png").unlink(missing_ok=True)

    (target / "index.html").write_text(html, encoding="utf-8")
    (target / ".nojekyll").touch()
    print(target)
