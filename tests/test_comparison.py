import unittest

import numpy as np
import pandas as pd

from cmi_weather.model_evaluation import proposal_comparison, proposal_pair_masks


class ProposalComparisonTests(unittest.TestCase):
    def test_both_families_use_the_same_eligible_rows_for_each_task(self):
        frame = pd.DataFrame({
            "actual_temp_f": [32, 45, 100, 10], "baseline_temp_f": [33, np.nan, 100, 10],
            "advanced_temp_f": [36, 45, np.inf, 10], "actual_weather": ["sunny", "cloudy", None, "rainy"],
            "baseline_weather": ["sunny", "sunny", "sunny", "rainy"],
            "advanced_weather": ["sunny", "cloudy", "snowy", "rainy"],
        })
        frame = frame.assign(**proposal_pair_masks(frame))
        self.assertEqual(frame.temperature_pair.tolist(), [True, False, False, True])
        self.assertEqual(frame.weather_pair.tolist(), [True, True, False, True])
        bundle = {"version": "test", "metadata": {1: {"weather": {"majority": "sunny"}}},
                  "family_candidates": {"baseline": {"temperature": "linear_regression", "weather": "logistic_regression"},
                                        "advanced": {"temperature": "random_forest_regression", "weather": "random_forest_classifier"}}}
        result = proposal_comparison(frame, bundle, 1)
        self.assertEqual((result["temperature_days"], result["weather_days"]), (2, 3))
        self.assertEqual(result["baseline"]["mae_f"], .5)
        self.assertEqual(result["advanced"]["mae_f"], 2)
        self.assertAlmostEqual(result["advanced"]["rmse_f"], np.sqrt(8))
        self.assertAlmostEqual(result["baseline"]["macro_f1"], (2 / 3 + 1) / 4)
        self.assertEqual(result["advanced"]["macro_f1"], .75)
        self.assertIsNone(result["proposal_temperature_target"]["met"])


if __name__ == "__main__":
    unittest.main()
