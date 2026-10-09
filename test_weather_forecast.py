import unittest

import numpy as np
import pandas as pd
import torch

from weather_forcast import (
    HORIZON_STEPS,
    TARGET_NAMES,
    TemporalConvNet,
    build_feature_frame,
    chronological_splits,
    make_dataset,
)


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
        self.assertEqual(frame["Secondary_Pressure_hPa_Available"].sum(), 0)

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


if __name__ == "__main__":
    unittest.main()
