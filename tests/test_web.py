"""The Flask view and Pages export must read the same monthly records."""
import json
import tempfile
import unittest
from pathlib import Path

from app import ASSET_VERSION, create_app, export_site


class WebExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.figures = self.root / "figures"
        self.figures.mkdir()
        self.app = create_app(data_dir=self.data, figures_dir=self.figures)
        self.index = {"updated_at": "2026-01-05T13:00:00Z",
                      "latest_complete_date": "2026-01-04", "start_date": "2026-01-01",
                      "months": ["2026-01"], "forecasts": [], "weather_classes": ["dry", "rainy", "snowy"]}
        (self.data / "index.json").write_text(json.dumps(self.index))

    def test_export_and_server_agree_under_project_subpath(self):
        payload = {"days": {"2026-01-04": {"target_date": "2026-01-04",
                                           "forecasts": [], "actual": None}}}
        (self.data / "2026-01.json").write_text(json.dumps(payload))
        site = export_site(self.app, self.root / "site")
        with self.app.test_client() as client:
            self.assertEqual(client.get("/").data, (site / "index.html").read_bytes())
            with client.get("/data/2026-01.json") as response:
                self.assertEqual(response.get_json(), payload)
            with client.get("/data/index.json") as response:
                self.assertEqual(response.get_json(), self.index)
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
            export_site(self.app, self.root / "site")
        self.assertFalse((self.root / "site/index.html").exists())

    def test_stale_four_class_index_cannot_be_exported_as_three_classes(self):
        self.index["weather_classes"] = ["sunny", "cloudy", "rainy", "snowy"]
        (self.data / "index.json").write_text(json.dumps(self.index))
        with self.assertRaisesRegex(ValueError, "dry, rainy and snowy"):
            export_site(self.app, self.root / "site")
        self.assertFalse((self.root / "site/index.html").exists())

    def test_two_model_families_and_comparison_charts(self):
        forecast = {"temperature_f": 32.0, "weather": "dry"}
        pair = {"lead_days": 1, "kind": "backtest", "baseline": forecast,
                "advanced": {"temperature_f": 41.0, "weather": "rainy"}}
        payload = {"days": {"2026-01-04": {"target_date": "2026-01-04",
            "forecasts": [], "comparison": pair, "actual": {"temp_f": 35, "weather": None}}}}
        (self.data / "2026-01.json").write_text(json.dumps(payload))
        for name in ("proposal_temperature.png", "proposal_temperature_c.png", "proposal_weather.png"):
            (self.figures / name).write_bytes(b"chart fixture")
        site = export_site(self.app, self.root / "site")
        html = (site / "index.html").read_text(encoding="utf-8")
        for family in ("baseline", "advanced"):
            for field in ("temp", "weather", "probs", "delta", "match", "mae", "rmse", "f1", "goal"):
                self.assertIn(f'id="{family}-{field}"', html)
        self.assertIn('Next-day temperature MAE goal', html)
        for model in ("Linear Regression", "Logistic Regression",
                      "Random Forest Regressor", "Random Forest Classifier"):
            self.assertIn(model, html)
        self.assertIn(f'data-figure-c="./figures/proposal_temperature_c.png?v={ASSET_VERSION}"', html)
        self.assertIn(f'src="./figures/proposal_weather.png?v={ASSET_VERSION}"', html)
        saved = json.loads((site / "data/2026-01.json").read_bytes())
        self.assertEqual(saved, payload)


if __name__ == "__main__":
    unittest.main()
