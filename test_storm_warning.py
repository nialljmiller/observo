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


def with_history(data, days=8, daily_change=None):
    """``data`` preceded by days with the same values, or with ``daily_change`` applied."""
    earlier = [data.assign(Timestamp=data["Timestamp"] - pd.Timedelta(days=day)) for day in range(days, 0, -1)]
    return pd.concat([daily_change(part) if daily_change else part for part in earlier] + [data], ignore_index=True)


def quiet(part):
    """The same day without any change of humidity or temperature."""
    return part.assign(Ambient_Humidity_percent_Smoothed=55.0, Ambient_Temperature_C_Smoothed=22.0,
                       Secondary_Pressure_hPa_Smoothed=1012.0)


class StormWarningTests(unittest.TestCase):
    def test_usual_changes_for_the_hour_are_not_scored(self):
        evening = fixture(pressure_drop=6, humidity_rise=24, temperature_change=-5)
        alone, usual = evening, with_history(evening)
        unusual = with_history(evening, daily_change=quiet)
        self.assertGreaterEqual(calculate_storm_outlook(alone)["score"], 60)  # nothing to compare with
        self.assertLess(calculate_storm_outlook(usual)["score"], 5)  # normals are 10-minute means
        self.assertEqual(calculate_storm_outlook(unusual)["score"], calculate_storm_outlook(alone)["score"])
        self.assertIn("usual at this hour", calculate_storm_outlook(usual)["evidence"][0])
        rain = {name: calculate_rain_evidence(data) for name, data in (("usual", usual), ("unusual", unusual))}
        for part in ("humidity_above_normal", "humidity_rise", "cooling"):
            self.assertLess(rain["usual"]["components"][part], 1.5)
            self.assertGreater(rain["unusual"]["components"][part], 0)

    def test_normal_uses_only_enough_earlier_days(self):
        from daily_normal import DailyNormal
        column, day = "Ambient_Humidity_percent_Smoothed", fixture(humidity_rise=12)
        end = day["Timestamp"].iloc[-1]
        self.assertTrue(np.isnan(DailyNormal(with_history(day, days=4), [column]).level(column, end)))
        data = with_history(day, days=5)
        before = DailyNormal(data, [column])
        self.assertAlmostEqual(before.level(column, end), 67, delta=.5)
        self.assertAlmostEqual(before.change(column, end, pd.Timedelta(hours=1)), 4, delta=.3)
        later = pd.concat([data, day.assign(Timestamp=day["Timestamp"] + pd.Timedelta(days=1), **{column: 0.0})])
        self.assertEqual(DailyNormal(later, [column]).level(column, end), before.level(column, end))
        self.assertTrue(np.isnan(DailyNormal(data, ["absent"]).level("absent", end)))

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

    def test_normal_dusk_is_not_scored_but_daytime_darkening_is(self):
        from unittest import mock
        from daylight import hours_to_sunset
        place = (40.0, -75.0)
        # Near Philadelphia, where sunset on 21 December is about 16:39 EST.
        self.assertAlmostEqual(hours_to_sunset("2026-12-21T21:39:00Z", *place), 0.0, delta=0.1)
        self.assertAlmostEqual(hours_to_sunset("2026-12-22T01:39:00Z", *place), -4.0, delta=0.1)
        self.assertGreater(hours_to_sunset("2026-12-22T12:30:00Z", *place), 9.0)  # morning

        def darkening(end):
            data = fixture()
            data["Timestamp"] += pd.Timestamp(end) - data["Timestamp"].iloc[-1]
            data["Camera_Lux_Recent_Smoothed"] = np.geomspace(100000.0, 1000.0, len(data))
            return data

        for coordinates, end, storm_scored in (
            (place, "2026-12-21T17:30:00Z", True),    # 4.1 h before sunset
            (place, "2026-12-21T19:09:00Z", True),    # 2.5 h
            (place, "2026-12-21T20:39:00Z", False),   # 1 h
            (place, "2026-12-21T21:59:00Z", False),   # after sunset
            (None, "2026-12-21T20:39:00Z", True),     # no coordinates: as before
        ):
            with self.subTest(end=end, coordinates=coordinates), mock.patch("daylight._coordinates", return_value=coordinates):
                storm = calculate_storm_outlook(darkening(end))
                self.assertEqual(storm["components"]["light"] > 0, storm_scored)
                self.assertIsNotNone(storm["metrics"]["daylight_lux_ratio"])
                self.assertEqual(any("lux fell" in text for text in storm["evidence"]), storm_scored)

    def test_missing_sensors_are_not_reported_as_quiet_weather(self):
        no_pressure = fixture(humidity_rise=1)
        no_pressure["Secondary_Pressure_hPa_Smoothed"] = np.nan
        outlook = calculate_storm_outlook(no_pressure)
        self.assertEqual(outlook["level"], "normal")
        self.assertIn("Pressure not available", outlook["evidence"][0])
        nothing = no_pressure.copy()
        nothing[["Ambient_Humidity_percent_Smoothed", "Ambient_Temperature_C_Smoothed"]] = np.nan
        self.assertEqual(calculate_storm_outlook(nothing)["level"], "unknown")
        rain = calculate_rain_stream(nothing)
        self.assertEqual((rain["level"], rain["approach_level"]), ("unknown", "unknown"))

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

    @staticmethod
    def _watch(identifier, sent, **properties):
        return {"id": identifier, "properties": {
            "id": identifier, "event": "Tornado Watch", "status": "Actual", "messageType": "Alert",
            "sent": sent, "effective": sent, "onset": sent, "ends": "2026-12-07T10:00:00Z",
            "expires": "2026-12-07T10:00:00Z", "headline": "Tornado Watch issued", **properties,
        }}

    def test_cancelled_replaced_and_test_alerts_are_not_active(self):
        watch = self._watch("a", "2026-12-07T03:09:00Z")
        cancel = self._watch("b", "2026-12-07T06:26:00Z", messageType="Cancel", expires="2026-12-07T06:41:27Z",
                             headline="The Tornado Watch has been cancelled.", references=[{"identifier": "a"}])
        update = self._watch("c", "2026-12-07T04:00:00Z", messageType="Update", references=[{"identifier": "a"}])
        drill = self._watch("d", "2026-12-07T03:09:00Z", status="Test")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "alerts.csv"
            active = lambda at: [item["id"] for item in current_alert_summary(
                update_alert_history([], path, at), at)["active"]]
            update_alert_history([watch, drill], path)
            self.assertEqual(active("2026-12-07T03:30:00Z"), ["a"])
            update_alert_history([update], path)
            self.assertEqual(active("2026-12-07T04:30:00Z"), ["c"])
            path.unlink()
            history = update_alert_history([watch, cancel], path)
            self.assertEqual(len(history), 2)  # the archive keeps both
            self.assertEqual(active("2026-12-07T07:00:00Z"), [])

    def test_failed_request_reveals_no_coordinates_and_is_not_reported_as_clear(self):
        import json
        import subprocess
        from unittest import mock
        from storm_alerts import refresh_official_alerts
        failures = (
            subprocess.CalledProcessError(22, ["curl", "https://example/alerts?point=12.34567,-76.54321"]),
            subprocess.TimeoutExpired(["curl", "https://example/alerts?point=12.34567,-76.54321"], 25),
        )
        for failure in failures:
            for age, status in ((10, "clear"), (120, "unavailable")):
                with self.subTest(failure=type(failure).__name__, age=age), tempfile.TemporaryDirectory() as directory:
                    base = Path(directory)
                    (base / "config").mkdir()
                    (base / "config" / "storm_alerts.json").write_text(
                        '{"latitude": 12.34567, "longitude": -76.54321}', encoding="utf-8")
                    refreshed = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=age)
                    status_file = base / "official_storm_alerts.json"
                    status_file.write_text(json.dumps({"refreshed_at": refreshed.isoformat()}), encoding="utf-8")
                    with mock.patch("storm_alerts.subprocess.run", side_effect=failure):
                        _, summary = refresh_official_alerts(base)
                    self.assertEqual(summary["status"], status)
                    self.assertTrue(summary["error"])
                    self.assertNotIn("12.34567", status_file.read_text(encoding="utf-8"))

    def test_coordinate_config_is_private_and_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config"
            config.mkdir()
            (config / "storm_alerts.json").write_text(
                '{"latitude": 40.0123456, "longitude": -75.0123456}', encoding="utf-8"
            )
            self.assertEqual(load_station_coordinates(directory), (40.0123456, -75.0123456))

    def test_learned_probability_needs_validated_skill(self):
        from storm_model import has_validated_skill
        self.assertFalse(has_validated_skill({}))
        self.assertFalse(has_validated_skill({"validation": None}))
        self.assertFalse(has_validated_skill({"validation": {"roc_auc": .68, "precision": 0.0, "recall": 0.0}}))
        self.assertTrue(has_validated_skill({"validation": {"roc_auc": .8, "precision": .2, "recall": .5}}))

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

    def test_rain_history_keeps_growing_and_fills_a_gap(self):
        from rain_detection import _update_history
        first = fixture(humidity_rise=8)
        later = fixture(humidity_rise=8)
        later["Timestamp"] += pd.Timedelta(minutes=5)
        after_gap = fixture(humidity_rise=8)
        after_gap["Timestamp"] += pd.Timedelta(days=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rain.csv"
            before = _update_history(first, calculate_rain_stream(first), path)
            # The file now holds space-separated times; the new row has an ISO "T" time.
            grown = _update_history(later, calculate_rain_stream(later), path)
            self.assertEqual(len(grown), len(before) + 1)
            self.assertEqual(grown["Timestamp"].max(), later["Timestamp"].max())
            filled = _update_history(after_gap, calculate_rain_stream(after_gap), path)
            self.assertGreater(len(filled), len(grown) + 5)
            self.assertEqual(filled["Timestamp"].max(), after_gap["Timestamp"].max())
            self.assertFalse(filled["Timestamp"].duplicated().any())
            self.assertEqual(len(pd.read_csv(path)), len(filled))

    def test_rain_evidence_is_independent_and_responds_to_cooling_humidification(self):
        data = with_history(fixture(humidity_rise=18, temperature_change=-4), daily_change=quiet)
        result = calculate_rain_evidence(data)
        self.assertGreaterEqual(result["score"], 45)
        self.assertIn(result["level"], {"possible", "likely"})
        stream = calculate_rain_stream(data)
        self.assertGreater(stream["approach_score"], 45)
        self.assertIn(stream["approach_level"], {"watch", "developing"})


if __name__ == "__main__":
    unittest.main()
