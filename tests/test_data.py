import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from cmi_weather.data import WEATHER, ZONE, build_tables, quality_summary, save_table, weather_evidence


def observations(start, end):
    hours = pd.date_range(pd.Timestamp(start, tz=ZONE).tz_convert("UTC"),
                          pd.Timestamp(end, tz=ZONE).tz_convert("UTC"), freq="h")[:-1]
    values = {"station": "CMI", "tmpf": "50", "dwpf": "37", "relh": "70", "mslp": "1008",
              "p01i": "0.00", "drct": "0", "sknt": "0", "skyc1": "SCT", "skyc2": "M",
              "skyc3": "M", "skyc4": "M", "wxcodes": "M"}
    frame = pd.DataFrame(values, index=np.arange(len(hours)))
    frame["valid_utc"] = hours + pd.Timedelta(minutes=53)
    frame["metar"] = frame.valid_utc.dt.strftime("KCMI %d%H%MZ AUTO 00000KT 10SM SCT100 10/03 A3000 RMK AO2")
    return frame


class ObservationsTests(unittest.TestCase):
    def test_native_fahrenheit_preserved_in_features_labels_and_hourly_archive(self):
        raw = observations("2025-03-01", "2025-03-11")
        raw["tmpf"], raw["dwpf"] = "41.36", "33.26"
        as_of = pd.Timestamp("2025-03-11", tz=ZONE).tz_convert("UTC")
        features, actuals, hourly = build_tables(raw, raw.iloc[:0], as_of)
        for key in ("temp_f_latest", "temp_mean_to_cutoff", "temp_mean_lag1"):
            self.assertAlmostEqual(features.loc["2025-03-09", key], 41.36)
        for key in ("dew_f_latest", "dew_mean_to_cutoff", "dew_mean_lag1"):
            self.assertAlmostEqual(features.loc["2025-03-09", key], 33.26)
        self.assertAlmostEqual(actuals.loc["2025-03-09", "temp_f"], 41.36)
        self.assertTrue(hourly.temp_f.eq(41.36).all())

    def test_observed_weather_not_remarks_vicinity_or_blowing_snow(self):
        self.assertEqual(weather_evidence("M", "KCMI 012253Z VCSH BLSN CLR RMK AO2 RAB15"),
                         (False, False, False, True))
        self.assertEqual(weather_evidence("M", "KCMI 012253Z -RASN OVC008 RMK AO2"),
                         (True, True, False, True))
        self.assertEqual(weather_evidence("M", "KCMI 012253Z CLR RMK PWINO"), (False, False, False, False))
        self.assertTrue(weather_evidence("M", "KCMI 012253Z UP OVC020")[2])

    def test_dst_qualified_daily_means_and_sky_labels(self):
        for start, end, target, expected in [
            ("2025-03-01", "2025-03-11", "2025-03-09", 23),
            ("2025-10-25", "2025-11-05", "2025-11-02", 25),
        ]:
            with self.subTest(target=target):
                raw = observations(start, end)
                # A higher overcast layer counts even with scattered low clouds.
                raw["skyc2"] = "OVC"
                as_of = pd.Timestamp(end, tz=ZONE).tz_convert("UTC")
                _, targets, _ = build_tables(raw, raw.iloc[:0], as_of)
                day = targets.loc[target]
                self.assertEqual(day.expected_hours, expected)
                self.assertEqual(day.temp_hours, expected)
                self.assertAlmostEqual(day.temp_f, 50.0)
                self.assertEqual(day.weather, "dry")
                self.assertEqual(day.weather_reason, "dry_cloudy")
                self.assertEqual(targets.iloc[-1].temp_reason, "day_in_progress")

    def test_cutoff_and_specials_are_independent_of_daily_predictors(self):
        raw = observations("2025-02-01", "2025-02-13")
        as_of = pd.Timestamp("2025-02-13", tz=ZONE).tz_convert("UTC")
        issue = pd.Timestamp("2025-02-10")
        features, _, _ = build_tables(raw, raw.iloc[:0], as_of)
        after = raw.valid_utc >= pd.Timestamp("2025-02-10 19:46", tz=ZONE)
        raw.loc[after, "tmpf"] = "86"
        special = raw.loc[[raw.index[after][0]]].copy()
        special["metar"] = "KCMI 110211Z -RASN BKN020 RMK AO2"
        special["p01i"] = "0.5"
        changed, targets, _ = build_tables(raw, special, as_of)
        pd.testing.assert_series_equal(changed.loc[issue], features.loc[issue])
        self.assertAlmostEqual(targets.loc[issue, "temp_f"], (19 * 50 + 5 * 86) / 24)
        self.assertEqual(targets.loc[issue, "weather"], "snowy")
        self.assertEqual(changed.loc[issue, "precip_mm_to_cutoff"], 0)

    def test_unknown_day_preserves_temperature_and_trace(self):
        raw = observations("2025-05-01", "2025-05-12")
        selected = raw.valid_utc == pd.Timestamp("2025-05-09 12:53", tz=ZONE)
        raw.loc[selected, "p01i"] = "0.0001"
        item = raw.loc[selected].copy()
        item["valid_utc"] += pd.Timedelta(minutes=1)
        item["p01i"] = "2"
        raw = pd.concat([raw, item], ignore_index=True)
        as_of = pd.Timestamp("2025-05-12", tz=ZONE).tz_convert("UTC")
        features, targets, _ = build_tables(raw, raw.iloc[:0], as_of)
        self.assertEqual(targets.loc["2025-05-09", "weather_reason"], "unresolved_precipitation")
        self.assertEqual(targets.loc["2025-05-09", "temp_f"], 50)
        self.assertEqual(features.loc["2025-05-10", "trace_hours_lag1"], 1)
        self.assertEqual(features.loc["2025-05-10", "precip_mm_lag1"], 0)

    def test_dry_requires_sky_coverage_but_observed_rain_is_sufficient(self):
        raw = observations("2025-05-01", "2025-05-12")
        raw["skyc1"] = "M"
        rainy = raw.valid_utc.eq(pd.Timestamp("2025-05-09 12:53", tz=ZONE))
        raw.loc[rainy, "metar"] = "KCMI 091753Z -RA BKN020 RMK AO2"
        as_of = pd.Timestamp("2025-05-12", tz=ZONE).tz_convert("UTC")
        _, targets, _ = build_tables(raw, raw.iloc[:0], as_of)
        self.assertEqual(targets.loc["2025-05-09", ["weather", "weather_reason"]].tolist(),
                         ["rainy", "observed_rain"])
        self.assertEqual(targets.loc["2025-05-10", ["weather", "weather_reason"]].tolist(),
                         ["", "insufficient_daylight_sky"])

    def test_temperature_rejects_missing_quarter_even_at_75_percent(self):
        raw = observations("2025-06-01", "2025-06-12")
        selected = raw.valid_utc.dt.tz_convert(ZONE).dt.hour < 6
        raw.loc[selected, "tmpf"] = "M"
        as_of = pd.Timestamp("2025-06-12", tz=ZONE).tz_convert("UTC")
        _, targets, _ = build_tables(raw, raw.iloc[:0], as_of)
        day = targets.loc["2025-06-10"]
        self.assertEqual(day.temp_hours, 18)
        self.assertTrue(pd.isna(day.temp_f))
        self.assertEqual(day.weather, "dry")
        self.assertEqual(day.weather_reason, "dry_clear")

    def test_recent_refresh_migrates_old_dry_labels_and_annual_quality(self):
        days = pd.date_range("2025-12-29", "2026-01-02").strftime("%Y-%m-%d")
        legacy = pd.DataFrame({
            "target_date": days, "expected_hours": 24, "temp_hours": 24, "weather_hours": 24, "temp_f": 40,
            "weather": ["sunny", "cloudy", "", "rainy", "cloudy"],
            "weather_reason": ["dry_clear", "dry_cloudy", "unresolved_precipitation", "observed_rain", "dry_cloudy"],
        })
        replacement = legacy.tail(1).assign(weather="snowy", weather_reason="observed_snow")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "actuals.csv"
            legacy.to_csv(path, index=False)
            for _ in range(2):
                save_table(replacement, path, "target_date", recent=True, replace_since=days[-1])
            migrated = pd.read_csv(path, keep_default_na=False)
        self.assertEqual(migrated.weather.tolist(), ["dry", "dry", "", "rainy", "snowy"])
        self.assertEqual(migrated.weather_reason.iloc[:2].tolist(), ["dry_clear", "dry_cloudy"])
        migrated.index = pd.to_datetime(migrated.target_date)
        quality = quality_summary(migrated).set_index("year")
        self.assertEqual(WEATHER, ("dry", "rainy", "snowy"))
        self.assertEqual(quality.loc[2025, ["dry_days", "unknown_weather_days"]].tolist(), [2, 1])
        self.assertEqual(quality.loc[2026, ["dry_days", "rainy_days", "snowy_days"]].tolist(), [0, 1, 1])
        self.assertNotIn("cloudy_days", quality.columns)


if __name__ == "__main__":
    unittest.main()
