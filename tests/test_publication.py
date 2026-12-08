from datetime import datetime, timezone
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from cmi_weather.publish import snapshot


class Publication(TestCase):
    def test_forecast_survives_retry_while_actuals_can_be_corrected(self):
        features = pd.DataFrame({"issue_date": ["2026-03-07", "2026-03-08"]})
        actuals = pd.DataFrame([dict(target_date="2026-03-07", temp_c=4.0, weather="sunny",
                                     temp_reason="ok", weather_reason="dry_clear",
                                     temp_hours=24, expected_hours=24)])
        now = datetime(2026, 3, 9, 1, 5, tzinfo=timezone.utc)
        def predict(bundle, selected, lead):
            return pd.DataFrame([dict(issue_date=issue, target_date=str((pd.Timestamp(issue)+pd.Timedelta(days=lead)).date()),
                                      last_observation_utc="2026-03-08T23:53Z", temp_c=6.0, weather="sunny",
                                      model_version="v1", p_sunny=1., p_cloudy=0., p_rainy=0., p_snowy=0.)
                                 for issue in selected.issue_date])
        with patch("cmi_weather.publish.forecast", side_effect=predict):
            state = snapshot({}, features, actuals, {}, now, bootstrap=True)
        versions = state["2026-03-09"]["forecasts"]
        self.assertEqual({x["lead_days"] for x in versions}, {1, 2})
        official = next(x for x in versions if x["lead_days"] == 1)
        self.assertEqual(official["issue_time"], "2026-03-08T20:00:00-05:00")
        self.assertEqual(official["kind"], "live")
        actuals.loc[0,"temp_c"] = 4.5
        with patch("cmi_weather.publish.forecast", side_effect=AssertionError("reissued a saved forecast")):
            snapshot(state, features, actuals, {}, now)
        self.assertEqual(state["2026-03-07"]["actual"]["temp_c"], 4.5)
        self.assertEqual(official["published_at"], now.isoformat())
