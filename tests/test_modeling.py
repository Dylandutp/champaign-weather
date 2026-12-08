import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cmi_weather.model_evaluation import attach_nws, chart_temperature, persistence, reference_scores
from cmi_weather.modeling import WEATHER, eligible_training_mask, forecast, horizon_frame


class ConstantTemperature:
    def predict(self, values):
        return np.full(len(values), 12.0)


class UnorderedClasses:
    classes_ = np.array(["rainy", "sunny", "snowy", "cloudy"])

    def predict_proba(self, values):
        return np.tile([.7, .2, .08, .02], (len(values), 1))


class ModelContracts(unittest.TestCase):
    def test_unknown_evening_label_is_purged_at_year_boundary(self):
        data = pd.DataFrame({"target_date": ["2025-12-28", "2025-12-29", "2025-12-30", "2025-12-31"]})
        self.assertEqual(eligible_training_mask(data, "2026-01-01", 1).tolist(), [True, True, True, False])
        self.assertEqual(eligible_training_mask(data, "2026-01-01", 2).tolist(), [True, True, False, False])

    def test_forecasts_use_local_dates_and_named_probs_across_dst(self):
        inputs = pd.DataFrame({"issue_date": ["2026-03-07", "2026-10-31"],
                               "last_observation_utc": ["2026-03-08T01:45:00Z", "2026-11-01T00:45:00Z"],
                               "test_feature": [5, 6]})
        info = {"train_last_target": "2025-12-29", "features": ["test_feature"]}
        bundle = {"version": "unit", "temperature_unit": "F", "metadata": {2: {"temperature": info, "weather": info}},
                  "models": {2: {"temperature": ConstantTemperature(), "weather": UnorderedClasses()}}}
        result = forecast(bundle, inputs, 2)
        self.assertEqual(result.target_date.tolist(), ["2026-03-09", "2026-11-02"])
        self.assertEqual(result.temp_f.tolist(), [12.0, 12.0])
        self.assertEqual(result.weather.tolist(), ["rainy", "rainy"])
        self.assertTrue((result.p_rainy == .7).all())
        np.testing.assert_allclose(result[[f"p_{w}" for w in WEATHER]].sum(axis=1), 1)
        inputs.loc[1, "last_observation_utc"] = "2026-11-01T00:46:00Z"
        with self.assertRaisesRegex(ValueError, "cutoff"):
            horizon_frame(inputs, 1)

    def test_chart_temperature_offsets_apply_only_to_absolute_values(self):
        np.testing.assert_allclose(chart_temperature(np.array([32., 68.]), "C"), [0, 20])
        self.assertAlmostEqual(chart_temperature(5.4, "C", difference=True), 3.)
        self.assertEqual(chart_temperature(0., "C", difference=True), 0.)
        self.assertEqual(chart_temperature(32., "F"), 32.)
        self.assertEqual(chart_temperature(5.4, "F", difference=True), 5.4)

    def test_reference_cannot_use_late_issues_or_different_hour_sets(self):
        joined = pd.DataFrame({
            "target_date": ["2026-01-02", "2026-01-03", "2026-01-04"],
            "issue_date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "temp_hours": [24, 23, 24], "actual_temp_f": [1, 2, 3], "temp_f": [2, 2, 6],
            "persistence_temp_f": [-2, 2, 5]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nws.csv"
            pd.DataFrame({"target_date": joined.target_date, "valid_hours": [24, 22, 24],
                          "issue_time": ["2026-01-02T01:57Z", "2026-01-03T01:57Z", "2026-01-04T02:05Z"],
                          "nws_temp_f": [1.5, 4.1, 8.0]}).to_csv(path, index=False)
            report = reference_scores(attach_nws(joined, path))
        self.assertEqual(report["nws_paired_days"], 1)
        means = report["all_three_on_identical_days_and_hours"]
        self.assertEqual([means[k]["mae_f"] for k in ("model", "persistence", "NWS")], [1., 3., .5])

    def test_persistence_uses_last_complete_day_before_issue(self):
        actuals = pd.DataFrame({"target_date": ["2025-12-29", "2025-12-30", "2025-12-31"],
                                "temp_f": [-3, np.nan, 20]})
        self.assertEqual(persistence(["2025-12-31", "2026-01-01"], actuals).tolist(), [-3, 20])


if __name__ == "__main__":
    unittest.main()
