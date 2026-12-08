from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from cmi_weather.publish import read_history, snapshot


class Publication(TestCase):
    def test_forecast_survives_retry_while_actuals_can_be_corrected(self):
        features = pd.DataFrame({"issue_date": ["2026-03-07", "2026-03-08"]})
        actuals = pd.DataFrame([dict(target_date="2026-03-07", temp_f=39.2, weather="sunny",
                                     temp_reason="ok", weather_reason="dry_clear",
                                     temp_hours=24, expected_hours=24)])
        now = datetime(2026, 3, 9, 1, 5, tzinfo=timezone.utc)
        def predict(bundle, selected, lead):
            return pd.DataFrame([dict(issue_date=issue, target_date=str((pd.Timestamp(issue)+pd.Timedelta(days=lead)).date()),
                                      last_observation_utc="2026-03-08T23:53Z", temp_f=42.8, weather="sunny",
                                      model_version="v1", p_sunny=1., p_cloudy=0., p_rainy=0., p_snowy=0.)
                                 for issue in selected.issue_date])
        with patch("cmi_weather.publish.forecast", side_effect=predict):
            state = snapshot({}, features, actuals, {}, now, bootstrap=True)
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
