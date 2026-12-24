import itertools
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch

from weather_forcast import (
    GPU_CHECK_SECONDS,
    GPU_COOL_POLL_SECONDS,
    GPU_PAUSE_TEMP_C,
    GPU_RESUME_TEMP_C,
    HORIZON_STEPS,
    MAX_FILLED_OUTAGE_MINUTES,
    MAX_INPUT_GAP_FILL_MINUTES,
    TARGET_NAMES,
    GpuThermalGuard,
    GpuUnsafe,
    ImplausibleForecast,
    InsufficientForecastData,
    TemporalConvNet,
    WeatherForecaster,
    build_feature_frame,
    check_forecast_plausible,
    chronological_splits,
    make_dataset,
    _interpolate_short_gaps,
)

BME280_VALUES = ["BME280_Temperature_C", "BME280_Humidity_percent", "BME280_Pressure_hPa"]


def plausible_weather(days=4):
    """A gentle diurnal cycle; synthetic_weather() warms 1 C every five minutes."""
    count = days * 24 * 12 + 1
    timestamp = pd.date_range("2025-01-01", periods=count, freq="5min", tz="UTC")
    phase = 2 * np.pi * np.arange(count) / 288.0
    temperature = 15.0 + 5.0 * np.sin(phase)
    humidity = 60.0 - 10.0 * np.sin(phase)
    frame = pd.DataFrame({
        "Timestamp": timestamp,
        "Ambient_Temperature_C": temperature,
        "Ambient_Humidity_percent": humidity,
        "Combined_Temperature_C": temperature,
        "Combined_Humidity_percent": humidity,
        "DHT22_Temperature_C": temperature,
        "DHT22_Humidity_percent": humidity,
        "BME280_Temperature_C": temperature + 1.0,
        "BME280_Humidity_percent": humidity - 2.0,
        "BME280_Pressure_hPa": 1005.0 + 3.0 * np.cos(phase / 3),
        "Camera_Lux": np.maximum(0, 10_000 * np.sin(phase)),
    })
    return frame


def synthetic_weather(days=3, family="BME280"):
    count = days * 24 * 12 + 1
    timestamp = pd.date_range("2025-01-01", periods=count, freq="5min", tz="UTC")
    step = np.arange(count, dtype=float)
    temperature = 10.0 + step
    humidity = 80.0 - step * 0.01
    frame = pd.DataFrame({
        "Timestamp": timestamp,
        "Ambient_Temperature_C": temperature,
        "Ambient_Humidity_percent": humidity,
        "Combined_Temperature_C": temperature,
        "Combined_Humidity_percent": humidity,
        "DHT22_Temperature_C": temperature + 0.2,
        "DHT22_Humidity_percent": humidity + 0.3,
        "Camera_Lux": np.maximum(0, 10_000 * np.sin(step / 50)),
    })
    frame[f"{family}_Temperature_C"] = temperature - 0.2
    frame[f"{family}_Humidity_percent"] = humidity - 0.3
    frame[f"{family}_Pressure_hPa"] = 1010.0 + step * 0.001
    if family == "BME680":
        frame["BME680_Gas_Resistance_ohm"] = 50_000.0 + 100 * np.sin(step / 20)
    return frame


class ForecastPipelineTests(unittest.TestCase):
    def test_missing_bme_and_camera_remain_forecastable(self):
        weather = synthetic_weather()
        weather[[
            "BME280_Temperature_C", "BME280_Humidity_percent",
            "BME280_Pressure_hPa", "Camera_Lux",
        ]] = np.nan
        frame = build_feature_frame(weather)
        self.assertGreater(len(make_dataset(frame).targets), 0)
        # Absent sensors are not model inputs at all (previously zero-filled).
        for column in ("Secondary_Pressure_hPa", "Secondary_Pressure_hPa_Available",
                       "Pressure_Change_1h_hPa", "Camera_Lux", "Camera_Lux_Available"):
            self.assertNotIn(column, frame.columns)

    def test_sensor_lost_in_latest_window_is_dropped_and_forces_retraining(self):
        healthy = plausible_weather()
        lost = healthy.copy()
        lost.loc[lost.index[-30:], BME280_VALUES] = np.nan
        healthy_frame, lost_frame = build_feature_frame(healthy), build_feature_frame(lost)
        self.assertIn("Secondary_Pressure_hPa", healthy_frame.columns)
        for column in ("Secondary_Temperature_C", "Secondary_Humidity_percent", "Secondary_Pressure_hPa",
                       "Secondary_Pressure_hPa_Available", "Pressure_Change_3h_hPa"):
            self.assertNotIn(column, lost_frame.columns)
        self.assertIn("Camera_Lux", lost_frame.columns)
        # A model saved with the sensor cannot be loaded without it, so it is retrained.
        trained = WeatherForecaster(data=healthy)
        trained.train_and_select(epochs=1)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.pkl")
            trained.save_model(path)
            with self.assertRaises(ValueError):
                WeatherForecaster(data=lost).load_model(path)
            WeatherForecaster(data=healthy).load_model(path)

    def test_older_sensor_gap_is_filled_in_range_without_pressure_jumps(self):
        weather = plausible_weather()
        gap = slice(400, 460)  # five hours, well before the latest 12-hour window
        weather.loc[weather.index[gap], BME280_VALUES] = np.nan
        frame = build_feature_frame(weather)
        # The first two missing rows are forward-filled (limit=2) by design.
        self.assertEqual(frame["Secondary_Pressure_hPa_Available"].iloc[402:460].sum(), 0)
        self.assertGreater(frame["Secondary_Pressure_hPa"].min(), 1000.0)
        self.assertLess(frame["Pressure_Change_3h_hPa"].abs().max(), 10.0)

    def test_plausibility_guard(self):
        steps = np.arange(1, len(HORIZON_STEPS) + 1)
        calm_t, calm_h = 20.0 + 0.02 * steps, np.full(len(steps), 50.0)
        check_forecast_plausible("tree", 20.0, calm_t, calm_h)
        check_forecast_plausible("tree", 20.0, calm_t, np.full(len(steps), 103.0))
        for temperature, humidity in (
            (np.full(len(steps), 467.7), calm_h),          # outside the sensor range
            (np.r_[42.0, calm_t[1:]], calm_h),             # +22 C in five minutes
            (calm_t, np.full(len(steps), -40.0)),          # humidity far below 0 %
            (np.r_[np.nan, calm_t[1:]], calm_h),
        ):
            with self.assertRaises(ImplausibleForecast):
                check_forecast_plausible("tcn", 20.0, temperature, humidity)

    def test_predict_marks_implausible_model_unavailable_instead_of_clipping(self):
        forecaster = WeatherForecaster(data=plausible_weather())
        broken = np.zeros((1, len(TARGET_NAMES)), dtype=np.float32)
        broken[0, len(HORIZON_STEPS) - 1] = 450.0
        with mock.patch.object(forecaster, "_predict_model", return_value=broken):
            for model_name in ("ridge", "tree", "tcn"):
                with self.assertRaises(ImplausibleForecast):
                    forecaster.predict(model_name)
            # Baselines repeat observations and are not guarded.
            self.assertEqual(len(forecaster.predict("persistence")), len(HORIZON_STEPS))

    def test_dht_failure_falls_back_to_bme_and_keeps_dataset_valid(self):
        weather = synthetic_weather()
        weather[["DHT22_Temperature_C", "DHT22_Humidity_percent"]] = np.nan
        weather[["Combined_Temperature_C", "Combined_Humidity_percent"]] = np.nan
        frame = build_feature_frame(weather)
        np.testing.assert_allclose(
            frame["Combined_Temperature_C"],
            weather.set_index("Timestamp")["BME280_Temperature_C"],
        )
        np.testing.assert_allclose(
            frame["Combined_Humidity_percent"],
            weather.set_index("Timestamp")["BME280_Humidity_percent"],
        )
        self.assertGreater(len(make_dataset(frame).targets), 0)

    def test_direct_targets_cover_every_five_minutes_through_five_hours(self):
        dataset = make_dataset(build_feature_frame(synthetic_weather()))
        np.testing.assert_allclose(dataset.targets[0, :len(HORIZON_STEPS)], HORIZON_STEPS)
        np.testing.assert_allclose(
            dataset.targets[0, len(HORIZON_STEPS):],
            -0.01 * np.asarray(HORIZON_STEPS), atol=1e-4
        )
        self.assertEqual(dataset.targets.shape[1], len(TARGET_NAMES))

    def test_historical_bme680_remains_forecastable(self):
        frame = build_feature_frame(synthetic_weather(family="BME680"))
        self.assertGreater(len(make_dataset(frame).targets), 0)

    def test_chronological_splits_do_not_overlap(self):
        train, validation, test = chronological_splits(1000)
        self.assertLess(train.max(), validation.min())
        self.assertLess(validation.max(), test.min())
        self.assertEqual(len(train) + len(validation) + len(test), 1000)

    def test_tcn_emits_all_dense_temperature_and_humidity_targets(self):
        model = TemporalConvNet(input_features=22)
        output = model(torch.zeros(4, 144, 22))
        self.assertEqual(tuple(output.shape), (4, len(TARGET_NAMES)))


def with_station_gap(weather, minutes, ended_minutes_ago=10):
    """Delete every row of a station gap that ended ``ended_minutes_ago`` before the last row."""
    end = weather["Timestamp"].max() - pd.Timedelta(minutes=ended_minutes_ago)
    start = end - pd.Timedelta(minutes=minutes)
    keep = (weather["Timestamp"] < start) | (weather["Timestamp"] >= end)
    return weather[keep].reset_index(drop=True)


class InputGapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weather = plausible_weather()
        trained = WeatherForecaster(data=cls.weather)
        trained.train_and_select(epochs=1)
        cls.directory = tempfile.TemporaryDirectory()
        cls.model_path = os.path.join(cls.directory.name, "model.pkl")
        trained.save_model(cls.model_path)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def forecaster(self, weather):
        forecaster = WeatherForecaster(data=weather)
        forecaster.load_model(self.model_path)
        return forecaster

    def test_only_short_interior_runs_are_interpolated(self):
        index = pd.date_range("2025-01-01", periods=14, freq="5min", tz="UTC")
        values = pd.Series([np.nan, np.nan, 1.0, np.nan, np.nan, 4.0, 5.0,
                            np.nan, np.nan, np.nan, np.nan, 10.0, 11.0, np.nan], index=index)
        filled = _interpolate_short_gaps(values, 3)
        np.testing.assert_allclose(filled.iloc[2:7], [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertTrue(filled.iloc[[0, 1, 7, 8, 9, 10, 13]].isna().all())  # edges, and a run of 4 > 3

    def test_no_gap_uses_the_unfilled_frame(self):
        forecaster = self.forecaster(self.weather)
        for model_name in ("persistence", "seasonal", "ridge", "tree", "tcn"):
            forecaster.predict(model_name)
        self.assertIsNone(forecaster._input_frame)

    def test_short_station_gap_is_filled_for_inference_only(self):
        gapped = with_station_gap(self.weather, 30)
        forecaster = self.forecaster(gapped)
        # Training data stay unfilled: the gap rows are missing and no
        # sequence that contains them is a training sample.
        self.assertTrue(forecaster.frame["Combined_Temperature_C"].iloc[-6:-2].isna().any())
        self.assertEqual(len(forecaster.dataset.targets), len(make_dataset(build_feature_frame(gapped)).targets))
        complete = self.forecaster(self.weather).predict("tree")
        for model_name in ("ridge", "tree", "tcn"):
            forecast = forecaster.predict(model_name)
            self.assertEqual(len(forecast), len(HORIZON_STEPS))
            self.assertEqual(forecast["Issued_At"].iloc[0], self.weather["Timestamp"].max())
        filled = forecaster._input_frame["Combined_Temperature_C"]
        observed = build_feature_frame(self.weather)["Combined_Temperature_C"]
        # The first two missing bins are forward-filled as before (0.2 C off on
        # this cycle); the interpolated rest is closer.
        self.assertTrue(np.isfinite(filled.iloc[-144:]).all())
        self.assertLess((filled - observed).abs().max(), 0.25)
        self.assertLess((forecaster.predict("tree")["Predicted_Temperature_C"]
                         - complete["Predicted_Temperature_C"]).abs().max(), 1.0)

    def test_long_station_gap_leaves_only_the_baselines(self):
        gap = MAX_INPUT_GAP_FILL_MINUTES + 120
        forecaster = self.forecaster(with_station_gap(self.weather, gap))
        for model_name in ("ridge", "tree", "tcn"):
            with self.assertRaisesRegex(InsufficientForecastData, "incomplete"):
                forecaster.predict(model_name)
        for model_name in ("persistence", "seasonal"):
            forecast = forecaster.predict(model_name)
            self.assertEqual(len(forecast), len(HORIZON_STEPS))
            self.assertTrue(np.isfinite(forecast["Predicted_Temperature_C"]).all())

    def test_filling_keeps_the_sensor_selection_and_the_saved_model_format(self):
        gapped = with_station_gap(self.weather, 30)
        # The camera missed one reading in a row where the station reported:
        # it is excluded in both frames, decided on the unfilled bins.
        gapped.loc[gapped.index[-3], "Camera_Lux"] = np.nan
        unfilled = build_feature_frame(gapped)
        filled = build_feature_frame(gapped, max_gap_fill_minutes=MAX_INPUT_GAP_FILL_MINUTES)
        self.assertNotIn("Camera_Lux", unfilled.columns)
        self.assertEqual(list(unfilled.columns), list(filled.columns))
        self.assertTrue(np.isfinite(filled.iloc[-144:].to_numpy(dtype=float)).all())
        forecaster = self.forecaster(with_station_gap(self.weather, 30))
        forecaster.predict("tree")
        self.assertIsNotNone(forecaster._input_frame)
        path = os.path.join(self.directory.name, "resaved.pkl")
        forecaster.save_model(path)
        with open(path, "rb") as handle:
            import pickle
            keys = set(pickle.load(handle))
        with open(self.model_path, "rb") as handle:
            self.assertEqual(keys, set(pickle.load(handle)))
        self.assertFalse({"_raw_data", "_input_frame", "frame", "dataset"} & keys)


def thirty_second_weather(days=2):
    """Rows every 30 seconds, like the station; a gentle diurnal cycle."""
    count = days * 24 * 120
    timestamp = pd.date_range("2025-03-01 00:00:07", periods=count, freq="30s", tz="UTC")
    phase = 2 * np.pi * np.arange(count) / 2880.0
    temperature, humidity = 15.0 + 5.0 * np.sin(phase), 60.0 - 10.0 * np.sin(phase)
    return pd.DataFrame({"Timestamp": timestamp, "Combined_Temperature_C": temperature,
                         "Combined_Humidity_percent": humidity, "DHT22_Temperature_C": temperature,
                         "DHT22_Humidity_percent": humidity})


class FillLimitTests(unittest.TestCase):
    def window_complete(self, weather, outage, ended, fill):
        stop = weather["Timestamp"].max() - pd.Timedelta(minutes=ended)
        keep = (weather["Timestamp"] < stop - pd.Timedelta(minutes=outage)) | (weather["Timestamp"] >= stop)
        frame = build_feature_frame(weather[keep], max_gap_fill_minutes=fill)
        return bool(np.isfinite(frame.iloc[-144:].to_numpy(dtype=float)).all())

    def test_effective_outage_limit_with_30_second_rows(self):
        weather = thirty_second_weather()
        self.assertEqual(MAX_FILLED_OUTAGE_MINUTES, 60)
        alignments = np.arange(10.0, 15.0, 0.5)  # where the outage falls on the five-minute bins
        for outage in (20, 30, 60, 64):  # row-to-row 20.5 .. 64.5 minutes: always filled
            for ended in alignments:
                self.assertFalse(self.window_complete(weather, outage, ended, 0), (outage, ended))
                self.assertTrue(self.window_complete(weather, outage, ended, MAX_INPUT_GAP_FILL_MINUTES),
                                (outage, ended))
        for outage in (70, 75, 120):  # row-to-row 70.5 minutes and more: never filled
            for ended in alignments:
                self.assertFalse(self.window_complete(weather, outage, ended, MAX_INPUT_GAP_FILL_MINUTES),
                                 (outage, ended))

    def test_error_names_the_effective_outage_limit(self):
        weather = thirty_second_weather()
        stop = weather["Timestamp"].max() - pd.Timedelta(minutes=10)
        gapped = weather[(weather["Timestamp"] < stop - pd.Timedelta(minutes=90)) | (weather["Timestamp"] >= stop)]
        forecaster = WeatherForecaster(data=gapped, baselines_only=True)
        with self.assertRaisesRegex(InsufficientForecastData, "only station outages up to about 60 min are filled"):
            forecaster.predict("tree")
        # A baselines-only forecaster needs no training dataset and still issues the baselines.
        self.assertIsNone(forecaster.dataset)
        for model_name in ("persistence", "seasonal"):
            self.assertEqual(len(forecaster.predict(model_name)), len(HORIZON_STEPS))


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class GpuThermalGuardTests(unittest.TestCase):
    def make_guard(self, readings, **kwargs):
        clock, temps = FakeClock(), iter(readings)
        return GpuThermalGuard(lambda: next(temps), sleep=clock.sleep, clock=clock, **kwargs), clock

    def test_cool_gpu_keeps_training(self):
        guard, clock = self.make_guard([60, 65])
        guard.check(); clock.now += GPU_CHECK_SECONDS; guard.check()
        self.assertEqual((guard.pauses, guard.peak_c), (0, 65))

    def test_temperature_is_not_read_on_every_batch(self):
        # A second reading would run out of values and count as unreadable.
        guard, _ = self.make_guard([60])
        guard.check(); guard.check(); guard.check()
        self.assertEqual(guard.peak_c, 60)

    def test_hot_gpu_pauses_until_cool_then_carries_on(self):
        guard, clock = self.make_guard([85, 82, 76, GPU_RESUME_TEMP_C, 72])
        guard.check()
        self.assertEqual(guard.pauses, 1)
        self.assertEqual(guard.paused_seconds, 3 * GPU_COOL_POLL_SECONDS)
        clock.now += GPU_CHECK_SECONDS; guard.check()
        self.assertEqual((guard.pauses, guard.peak_c), (1, 85))

    def test_gpu_that_stays_hot_gives_up(self):
        guard, _ = self.make_guard(itertools.repeat(88), max_pause=60)
        with self.assertRaises(GpuUnsafe):
            guard.check()
        self.assertGreaterEqual(guard.paused_seconds, 60)

    def test_unreadable_temperature_counts_as_unsafe(self):
        def broken():
            raise RuntimeError("NVML not found")
        with self.assertRaises(GpuUnsafe):
            GpuThermalGuard(broken).check()

    def test_tcn_retrains_on_cpu_when_gpu_stays_hot(self):
        class HotGuard:
            pause_at, resume_at = GPU_PAUSE_TEMP_C, GPU_RESUME_TEMP_C

            def __init__(self, read_temp):
                pass

            def check(self):
                raise GpuUnsafe("GPU still 88 C after 300 s of pausing")

            def stats(self):
                return {"peak_gpu_temp_c": 88, "thermal_pauses": 1, "paused_seconds": 300.0}

        forecaster = WeatherForecaster(data=synthetic_weather(), device=torch.device("cuda"))
        with mock.patch("weather_forcast.GpuThermalGuard", HotGuard):
            report = forecaster.train_and_select(epochs=1)
        self.assertEqual(forecaster.device.type, "cpu")
        self.assertIn("tcn", forecaster.models)
        self.assertEqual(report["training_hardware"]["device"], "CPU")
        self.assertIn("88 C", report["training_hardware"]["gpu_fallback_reason"])
        self.assertEqual(report["training_hardware"]["thermal_pauses"], 1)


if __name__ == "__main__":
    unittest.main()
