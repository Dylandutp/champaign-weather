from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from cmi_weather.publish import read_history, save_history, snapshot


class Publication(TestCase):
    def test_forecast_survives_retry_while_actuals_can_be_corrected(self):
        features = pd.DataFrame({"issue_date": ["2026-03-07", "2026-03-08"]})
        actuals = pd.DataFrame([dict(target_date="2026-03-07", temp_f=39.2, weather="dry",
                                     temp_reason="ok", weather_reason="dry_clear",
                                     temp_hours=24, expected_hours=24)])
        now = datetime(2026, 3, 9, 1, 5, tzinfo=timezone.utc)
        def predict(bundle, selected, lead, family=None):
            return pd.DataFrame([dict(issue_date=issue, target_date=str((pd.Timestamp(issue)+pd.Timedelta(days=lead)).date()),
                                      last_observation_utc="2026-03-08T23:53Z", temp_f=39.6 if family=="baseline" else 42.8, weather="dry",
                                      model_version="v1", p_dry=1., p_rainy=0., p_snowy=0.)
                                 for issue in selected.issue_date])
        with patch("cmi_weather.publish.forecast", side_effect=predict):
            # A previously issued forecast remains intact when both research
            # models are subsequently backtested for that target date.
            archived = {"lead_days": 1, "model_version": "original", "temperature_f": 31.0}
            state = {"2026-03-08": {"target_date": "2026-03-08", "forecasts": [archived], "actual": None}}
            snapshot(state, features, actuals, {}, now, bootstrap=True)
        historical = state["2026-03-08"]
        self.assertEqual(historical["forecasts"], [archived])
        self.assertEqual(historical["comparison"]["kind"], "backtest")
        compare = state["2026-03-09"]["comparison"]
        self.assertEqual(compare["baseline"]["temperature_f"], 39.6)
        self.assertEqual(compare["advanced"]["temperature_f"], 42.8)
        versions = state["2026-03-09"]["forecasts"]
        self.assertEqual({x["lead_days"] for x in versions}, {1, 2})
        official = next(x for x in versions if x["lead_days"] == 1)
        self.assertEqual(official["issue_time"], "2026-03-08T20:00:00-05:00")
        self.assertEqual(official["kind"], "live")
        actuals.loc[0,"temp_f"] = 40.1
        with patch("cmi_weather.publish.forecast", side_effect=AssertionError("reissued a saved forecast")):
            snapshot(state, features, actuals, {}, now)
        self.assertEqual(state["2026-03-07"]["actual"]["temp_f"], 40.1)
        self.assertEqual(official["published_at"], now.isoformat())
        self.assertEqual(state["2026-03-09"]["comparison"], compare)

    def test_incremental_export_preserves_fixed_holdout_scores(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            now = datetime(2026, 3, 9, tzinfo=timezone.utc)
            scores = {"model_version": "v1", "temperature_days": 321}
            save_history({}, directory, now, scores)
            save_history({}, directory, now)
            manifest = json.loads((directory/"index.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["comparison_metrics"], scores)

    def test_unit_migration_preserves_original_issued_forecast(self):
        original = {"kind": "live", "temperature_c": 10.0, "model_version": "previous"}
        record = {"actual": {"temp_c": 0.0}, "forecasts": [original, {"kind": "backtest", "temperature_c": 9.0}]}
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "index.json").write_text(json.dumps({"months": ["2026-03"]}))
            (folder / "2026-03.json").write_text(json.dumps({"days": {"2026-03-07": record}}))
            migrated = read_history(folder, rebuild_legacy_backtests=True)["2026-03-07"]
            self.assertEqual(migrated["actual"]["temp_f"], 32.0)
            self.assertEqual(migrated["forecasts"], [{**original, "temperature_f": 50.0}])

    def test_weather_migration_preserves_live_calls_and_rebuilds_backtests(self):
        probabilities = {"sunny": .33, "cloudy": .24, "rainy": .40, "snowy": .03}
        values = {"weather": "rainy", "probabilities": probabilities, "temperature_f": 50.}
        live = {**values, "kind": "live", "model_version": "issued", "published_at": "2026-03-06T20:05:00-06:00"}
        comparison = {"kind": "live", "baseline": values, "advanced": {**values, "weather": "sunny"}}
        record = {"actual": {"weather": "cloudy"}, "comparison": comparison,
                  "forecasts": [live, {**live, "kind": "backtest"}]}
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "index.json").write_text(json.dumps({"months": ["2026-03"]}))
            (folder / "2026-03.json").write_text(json.dumps({"days": {"2026-03-07": record,
                "2026-03-08": {**record, "comparison": {**comparison, "kind": "backtest"}}}}))
            result = read_history(folder, rebuild_legacy_backtests=True)
            updated = result["2026-03-07"]
            self.assertEqual(updated["actual"]["weather"], "dry")
            issued, = updated["forecasts"]
            self.assertTrue(issued["weather_grouped_from_legacy"])
            self.assertEqual(issued["weather"], "rainy")
            self.assertEqual(issued["model_version"], "issued")
            self.assertEqual(issued["published_at"], live["published_at"])
            self.assertAlmostEqual(issued["probabilities"]["dry"], .57)
            self.assertEqual(updated["comparison"]["advanced"]["weather"], "dry")
            self.assertEqual(updated["comparison"]["baseline"]["weather"], "rainy")
            self.assertNotIn("comparison", result["2026-03-08"])
