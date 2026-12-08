"""The Flask view and Pages export must read the same monthly records."""
import json
import tempfile
import unittest
from pathlib import Path

from app import create_app, export_site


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
                      "months": ["2026-01"], "forecasts": []}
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
        self.assertIn('./static/weather.js', html)
        self.assertNotIn('href="/static/', html)
        for resource in ("weather.js", "weather-domain.mjs", "weather.css"):
            self.assertTrue((site / "static" / resource).is_file())
        self.assertTrue((site / ".nojekyll").is_file())

    def test_missing_advertised_month_prevents_partial_export(self):
        with self.assertRaises(FileNotFoundError):
            export_site(self.app, self.root / "site")
        self.assertFalse((self.root / "site/index.html").exists())


if __name__ == "__main__":
    unittest.main()
