import unittest

import numpy as np
import pandas as pd

from cmi_weather.model_evaluation import proposal_comparison, proposal_pair_masks


class ProposalComparisonTests(unittest.TestCase):
    def test_both_families_use_the_same_eligible_rows_for_each_task(self):
        frame = pd.DataFrame({
            "actual_temp_f": [32, 45, 100, 10], "baseline_temp_f": [33, np.nan, 100, 10],
            "advanced_temp_f": [36, 45, np.inf, 10], "actual_weather": ["dry", "snowy", None, "rainy"],
            "baseline_weather": ["dry", "dry", "dry", "rainy"],
            "advanced_weather": ["dry", "snowy", "snowy", "rainy"],
        })
        frame = frame.assign(**proposal_pair_masks(frame))
        self.assertEqual(frame.temperature_pair.tolist(), [True, False, False, True])
        self.assertEqual(frame.weather_pair.tolist(), [True, True, False, True])
        bundle = {"version": "test", "metadata": {1: {"weather": {"majority": "dry"}}},
                  "family_candidates": {"baseline": {"temperature": "linear_regression", "weather": "logistic_regression"},
                                        "advanced": {"temperature": "random_forest_regression", "weather": "random_forest_classifier"}}}
        result = proposal_comparison(frame, bundle, 1, target_f=5.0)
        self.assertEqual((result["temperature_days"], result["weather_days"]), (2, 3))
        self.assertEqual(result["baseline"]["mae_f"], .5)
        self.assertEqual(result["advanced"]["mae_f"], 2)
        self.assertAlmostEqual(result["advanced"]["rmse_f"], np.sqrt(8))
        self.assertAlmostEqual(result["baseline"]["macro_f1"], (2 / 3 + 1) / 3)
        self.assertEqual(result["advanced"]["macro_f1"], 1)
        self.assertEqual(result["baseline"]["confusion_labels"], ["dry", "rainy", "snowy"])
        self.assertEqual(result["baseline"]["confusion_matrix"], [[1, 0, 0], [0, 1, 0], [1, 0, 0]])
        self.assertAlmostEqual(result["baseline"]["classes"][0]["f2"], 5 / 6)
        self.assertEqual(result["proposal_temperature_target"], {
            "threshold_f": 5.0, "operator": "<", "met_by_family": {"baseline": True, "advanced": True}})
        # A displayed 5.00 may be just below the goal or equal to it.
        frame.loc[frame.temperature_pair, "baseline_temp_f"] = frame.loc[frame.temperature_pair, "actual_temp_f"] + 4.9999
        frame.loc[frame.temperature_pair, "advanced_temp_f"] = frame.loc[frame.temperature_pair, "actual_temp_f"] + 5.0
        boundary = proposal_comparison(frame, bundle, 1, target_f=5.0)
        self.assertEqual(boundary["proposal_temperature_target"]["met_by_family"], {"baseline": True, "advanced": False})


if __name__ == "__main__":
    unittest.main()
