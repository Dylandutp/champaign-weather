import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from cmi_weather.target_experiment import score_period, select_targets


class TemperatureTargetComparison(unittest.TestCase):
    def test_both_methods_use_the_same_anchors_and_only_completed_training_days(self):
        dates = pd.date_range("2025-01-01", periods=7)
        data = pd.DataFrame({"target_date": dates.strftime("%Y-%m-%d"),
                             "issue_date": (dates - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                             "last_observation_utc": "unused by the scoring function",
                             "temp_mean_to_cutoff": [10., np.nan, 20., 100., 50., np.nan, 60.],
                             "temp_f": [12., 400., 24., 700., 55., 100., np.nan]})
        models = {"linear_regression": DummyRegressor(), "random_forest_regression": DummyRegressor()}
        with patch("cmi_weather.target_experiment.predictors", return_value=models):
            summary, paired = score_period(data, data[["temp_mean_to_cutoff"]], "2025-01-05", "2025-01-07")
        self.assertEqual(summary["train_days"], 2)
        self.assertEqual(summary["last_train_target"], "2025-01-03")
        self.assertEqual((summary["candidate_days"], summary["paired_days"]), (3, 1))
        row = paired.iloc[0]
        self.assertEqual(row.actual_delta_f, 5.)
        self.assertEqual(row.baseline_direct_temp_f, 18.)
        self.assertEqual(row.baseline_predicted_delta_f, 3.)
        self.assertEqual(row.baseline_delta_temp_f, 53.)
        self.assertEqual(summary["scores"]["advanced"]["delta"]["mae_f"], 2.)

    def test_validation_ties_prefer_direct_but_a_material_improvement_selects_delta(self):
        scores = {"baseline": {"direct": {"mae_f": 5.}, "delta": {"mae_f": 4.9999995}},
                  "advanced": {"direct": {"mae_f": 4.}, "delta": {"mae_f": 3.9}}}
        frozen = select_targets({"2023": {"scores": scores}, "2024": {"scores": scores}})
        self.assertEqual(frozen["by_family"]["baseline"]["method"], "direct")
        self.assertEqual(frozen["by_family"]["advanced"]["method"], "delta")
        self.assertEqual(frozen["overall"], {"family": "advanced", "method": "delta", "mean_validation_mae_f": 3.9})


if __name__ == "__main__":
    unittest.main()
