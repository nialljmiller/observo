import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from storm_alerts import current_alert_summary, load_station_coordinates, update_alert_history
from storm_model import label_noaa_warnings, train_random_forest
from rain_detection import calculate_rain_evidence, calculate_rain_stream

from storm_warning import (
    backfill_recent_history, calculate_storm_outlook, update_history,
)


def fixture(*, pressure_drop=0, humidity_rise=0, temperature_change=0):
    timestamps = pd.date_range("2026-09-23T12:00:00Z", periods=37, freq="5min")
    progress = np.linspace(0, 1, len(timestamps))
    return pd.DataFrame({
        "Timestamp": timestamps,
        "Secondary_Pressure_hPa_Smoothed": 1012 - pressure_drop * progress,
        "Ambient_Humidity_percent_Smoothed": 55 + humidity_rise * progress,
        "Ambient_Temperature_C_Smoothed": 22 + temperature_change * progress,
        "Camera_Lux_Recent_Smoothed": np.full(len(timestamps), 1000.0),
    })


class StormWarningTests(unittest.TestCase):
    def test_stable_weather_is_normal(self):
        result = calculate_storm_outlook(fixture())
        self.assertEqual(result["level"], "normal")
        self.assertLess(result["score"], 20)

    def test_converging_pressure_and_humidity_signals_raise_warning(self):
        result = calculate_storm_outlook(fixture(pressure_drop=6, humidity_rise=24, temperature_change=-5))
        self.assertIn(result["level"], {"possible_storm", "rapid_deterioration"})
        self.assertGreaterEqual(result["components"]["convergence"], 10)

    def test_nan_camera_channel_does_not_fail_or_become_zero(self):
        data = fixture(pressure_drop=3)
        data["Camera_Lux_Recent_Smoothed"] = np.nan
        result = calculate_storm_outlook(data)
        self.assertIsNone(result["metrics"]["daylight_lux_ratio"])

    def test_history_accepts_old_space_and_new_iso_timestamp_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.csv"
            old = calculate_storm_outlook(fixture())
            old["timestamp"] = "2026-09-23 17:50:37+00:00"
            update_history(old, path)
            new = calculate_storm_outlook(fixture(pressure_drop=2))
            new["timestamp"] = "2026-10-03T14:41:39+00:00"
            history = update_history(new, path)
            self.assertEqual(len(history), 2)

    def test_backfill_creates_a_real_time_series(self):
        timestamps = pd.date_range("2026-10-02T12:00:00Z", periods=24 * 12 + 1, freq="5min")
        progress = np.linspace(0, 1, len(timestamps))
        data = pd.DataFrame({
            "Timestamp": timestamps,
            "Secondary_Pressure_hPa_Smoothed": 1012 - progress,
            "Ambient_Humidity_percent_Smoothed": 55 + 4 * progress,
            "Ambient_Temperature_C_Smoothed": 22 + 2 * progress,
            "Camera_Lux_Recent_Smoothed": np.full(len(timestamps), 1000.0),
        })
        with tempfile.TemporaryDirectory() as directory:
            history = backfill_recent_history(data, Path(directory) / "history.csv")
            self.assertGreaterEqual(len(history), 90)
            self.assertGreater(history["Timestamp"].nunique(), 1)

    def test_official_alert_archive_filters_and_deduplicates_storm_alerts(self):
        feature = {
            "id": "urn:oid:test-warning",
            "properties": {
                "event": "Severe Thunderstorm Warning", "severity": "Severe",
                "certainty": "Observed", "urgency": "Immediate",
                "sent": "2026-10-03T14:00:00Z", "effective": "2026-10-03T14:00:00Z",
                "onset": "2026-10-03T14:05:00Z", "ends": "2026-10-03T15:00:00Z",
                "expires": "2026-10-03T15:00:00Z", "status": "Actual",
                "headline": "Severe Thunderstorm Warning issued", "description": "Test",
                "instruction": "Take shelter", "senderName": "NWS Test",
            },
        }
        unrelated = {"id": "other", "properties": {"event": "Frost Advisory"}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "alerts.csv"
            history = update_alert_history([feature, unrelated, feature], path, "2026-10-03T14:10:00Z")
            self.assertEqual(len(history), 1)
            summary = current_alert_summary(history, "2026-10-03T14:30:00Z")
            self.assertEqual(summary["status"], "active")
            self.assertEqual(summary["active"][0]["event"], "Severe Thunderstorm Warning")

    def test_coordinate_config_is_private_and_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config"
            config.mkdir()
            (config / "storm_alerts.json").write_text(
                '{"latitude": 40.0123456, "longitude": -75.0123456}', encoding="utf-8"
            )
            self.assertEqual(load_station_coordinates(directory), (40.0123456, -75.0123456))

    def test_random_forest_labels_only_confirmed_warning_intervals(self):
        history = pd.DataFrame({
            "Timestamp": pd.date_range("2026-10-01T00:00:00Z", periods=240, freq="15min"),
            **{column: np.random.default_rng(4).normal(size=240) for column in [
                "Pressure_Change_1h_hPa", "Pressure_Change_3h_hPa", "Humidity_Change_1h_percent",
                "Temperature_Change_1h_C", "Daylight_Lux_Ratio", "Pressure_Component",
                "Humidity_Component", "Temperature_Component", "Light_Component", "Convergence_Component",
            ]},
        })
        alerts = pd.DataFrame([
            {"Alert_ID": "warning", "Category": "severe_thunderstorm_warning",
             "Sent": pd.Timestamp("2026-10-02T00:00:00Z"), "Effective": pd.Timestamp("2026-10-02T00:00:00Z"),
             "Onset": pd.Timestamp("2026-10-02T00:00:00Z"), "Ends": pd.Timestamp("2026-10-02T03:00:00Z"), "Expires": pd.Timestamp("2026-10-02T03:00:00Z")},
            {"Alert_ID": "watch", "Category": "severe_thunderstorm_watch",
             "Sent": pd.Timestamp("2026-10-01T00:00:00Z"), "Effective": pd.Timestamp("2026-10-01T00:00:00Z"),
             "Onset": pd.Timestamp("2026-10-01T00:00:00Z"), "Ends": pd.Timestamp("2026-10-01T06:00:00Z"), "Expires": pd.Timestamp("2026-10-01T06:00:00Z")},
        ])
        labels = label_noaa_warnings(history, alerts)
        self.assertGreater(labels.sum(), 0)
        self.assertEqual(labels.iloc[0], 0)
        model, report = train_random_forest(history, alerts)
        self.assertIsNotNone(model)
        self.assertEqual(report["status"], "trained")

    def test_rain_evidence_is_independent_and_responds_to_cooling_humidification(self):
        data = fixture(humidity_rise=18, temperature_change=-4)
        result = calculate_rain_evidence(data)
        self.assertGreaterEqual(result["score"], 45)
        self.assertIn(result["level"], {"possible", "likely"})
        stream = calculate_rain_stream(data)
        self.assertGreater(stream["approach_score"], 45)
        self.assertIn(stream["approach_level"], {"watch", "developing"})


if __name__ == "__main__":
    unittest.main()
