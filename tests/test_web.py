"""The Pages exporter builds a self-contained static forecast site."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from app import ASSET_VERSION, export_site


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class WebExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.figures = self.root / "figures"
        self.figures.mkdir()
        self.site = self.root / "site"
        self.index = {"updated_at": "2026-01-05T13:00:00Z",
                      "latest_complete_date": "2026-01-04", "start_date": "2026-01-01",
                      "months": ["2026-01"], "forecasts": [], "weather_classes": ["dry", "rainy", "snowy"]}
        (self.data / "index.json").write_text(json.dumps(self.index))

    def export(self):
        return export_site(self.site, data_dir=self.data, figures_dir=self.figures)

    def test_export_preserves_monthly_records_and_project_relative_assets(self):
        payload = {"days": {"2026-01-04": {"target_date": "2026-01-04",
                                           "forecasts": [], "actual": None}}}
        (self.data / "2026-01.json").write_text(json.dumps(payload))
        site = self.export()
        self.assertEqual(json.loads((site / "data/index.json").read_bytes()), self.index)
        self.assertEqual(json.loads((site / "data/2026-01.json").read_bytes()), payload)
        html = (site / "index.html").read_text(encoding="utf-8")
        self.assertIn(f'./static/weather.js?v={ASSET_VERSION}', html)
        self.assertIn(f'./static/weather.css?v={ASSET_VERSION}', html)
        self.assertIn(f'./weather-domain.mjs?v={ASSET_VERSION}', (site / "static/weather.js").read_text(encoding="utf-8"))
        self.assertIn("Dry includes sunny and cloudy days", html)
        self.assertNotIn('href="/static/', html)
        for resource in ("weather.js", "weather-domain.mjs", "weather.css"):
            self.assertTrue((site / "static" / resource).is_file())
        self.assertTrue((site / ".nojekyll").is_file())

    def test_missing_advertised_month_prevents_partial_export(self):
        with self.assertRaises(FileNotFoundError):
            self.export()
        self.assertFalse((self.root / "site/index.html").exists())

    def test_stale_four_class_index_cannot_be_exported_as_three_classes(self):
        self.index["weather_classes"] = ["sunny", "cloudy", "rainy", "snowy"]
        (self.data / "index.json").write_text(json.dumps(self.index))
        with self.assertRaisesRegex(ValueError, "dry, rainy and snowy"):
            self.export()
        self.assertFalse((self.root / "site/index.html").exists())

    def test_malformed_month_manifest_or_snapshot_is_rejected(self):
        for months, snapshot in [(["../2026-01"], {"days": {}}), (["2026-01"], {"days": []})]:
            with self.subTest(months=months):
                (self.data / "index.json").write_text(json.dumps({**self.index, "months": months}))
                (self.data / "2026-01.json").write_text(json.dumps(snapshot))
                with self.assertRaises(ValueError):
                    self.export()
                self.assertFalse((self.site / "index.html").exists())

    def test_two_model_families_and_comparison_charts(self):
        forecast = {"temperature_f": 32.0, "weather": "dry"}
        pair = {"lead_days": 1, "kind": "backtest", "baseline": forecast,
                "advanced": {"temperature_f": 41.0, "weather": "rainy"}}
        payload = {"days": {"2026-01-04": {"target_date": "2026-01-04",
            "forecasts": [], "comparison": pair, "actual": {"temp_f": 35, "weather": None}}}}
        (self.data / "2026-01.json").write_text(json.dumps(payload))
        for name in ("proposal_temperature.png", "proposal_temperature_c.png", "proposal_weather.png"):
            (self.figures / name).write_bytes(b"chart fixture")
        site = self.export()
        html = (site / "index.html").read_text(encoding="utf-8")
        for family in ("baseline", "advanced"):
            for field in ("temp", "weather", "probs", "delta", "match", "mae", "rmse", "f1", "goal"):
                self.assertIn(f'id="{family}-{field}"', html)
        self.assertIn('Next-day temperature MAE goal', html)
        for model in ("Linear Regression", "Logistic Regression",
                      "Random Forest Regressor", "Random Forest Classifier"):
            self.assertIn(model, html)
        self.assertIn(f'data-figure-c="./figures/proposal_temperature_c.png?v={ASSET_VERSION}"', html)
        self.assertIn(f'data-figure-f="./figures/proposal_temperature.png?v={ASSET_VERSION}"', html)
        self.assertIn('data-unit-choice="F"', html)
        self.assertIn('data-unit-choice="C"', html)
        self.assertIn(f'src="./figures/proposal_weather.png?v={ASSET_VERSION}"', html)
        for name in ("proposal_temperature.png", "proposal_temperature_c.png", "proposal_weather.png"):
            self.assertEqual((site / "figures" / name).read_bytes(), b"chart fixture")
        saved = json.loads((site / "data/2026-01.json").read_bytes())
        self.assertEqual(saved, payload)

    def test_missing_celsius_figure_prevents_partial_export(self):
        (self.data / "2026-01.json").write_text('{"days": {}}')
        (self.figures / "temperature_mae.png").write_bytes(b"chart fixture")
        with self.assertRaises(FileNotFoundError):
            self.export()
        self.assertFalse((self.site / "index.html").exists())

    def test_stdlib_cli_exports_pages_by_default_and_with_export_alias(self):
        month = {"days": {"2026-01-04": {"target_date": "2026-01-04", "actual": None, "forecasts": []}}}
        (self.data / "2026-01.json").write_text(json.dumps(month))
        chart = "weather_confusion_matrix.png"
        (self.figures / chart).write_bytes(b"chart fixture")
        for args, output_name in [([], "default"), (["export"], "explicit")]:
            with self.subTest(args=args):
                site = self.root / output_name
                env = dict(os.environ, CMI_WEB_DATA_DIR=str(self.data), CMI_FIGURES_DIR=str(self.figures),
                           CMI_SITE_DIR=str(site), PYTHONPATH="")
                completed = subprocess.run([sys.executable, "-S", str(APP_PATH), *args], cwd=self.root,
                                           env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                html = (site / "index.html").read_text(encoding="utf-8")
                self.assertIn("Daily weather forecast", html)
                self.assertIn(f'./figures/{chart}?v={ASSET_VERSION}', html)
                self.assertTrue((site / "static/weather.js").is_file())
                self.assertTrue((site / ".nojekyll").is_file())
                self.assertEqual((site / "figures" / chart).read_bytes(), b"chart fixture")
                self.assertEqual(json.loads((site / "data/index.json").read_bytes()), self.index)
                self.assertEqual(json.loads((site / "data/2026-01.json").read_bytes()), month)


if __name__ == "__main__":
    unittest.main()
