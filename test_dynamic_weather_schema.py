import io
import stat
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from server_weather_ingest import merge_weather_into_master, parse_weather_csv
from server_weather_processing import (
    check_sensor_validity, derive_metrics, generate_plots,
    materialize_dht_gpio_traces, save_latest_copy,
)
from weather_schema import (
    BME280_COLUMNS, BME680_COLUMNS, WEATHER_COMMON_PREFIX,
    WEATHER_COMMON_SUFFIX, canonical_weather_columns,
    normalize_environmental_sensor_columns,
)


def weather_frame(dht_count=0, family="BME280"):
    sensor_columns = BME280_COLUMNS if family == "BME280" else BME680_COLUMNS
    columns = canonical_weather_columns(sensor_columns + [
        f"DHT22_{slot}_{field}"
        for slot in range(1, dht_count + 1)
        for field in ("GPIO", "Temperature_C", "Humidity_percent")
    ])
    row = {column: np.nan for column in columns}
    row.update({
        "Timestamp": "2026-09-15T20:24:42Z",
        "Ambient_Temperature_C": 20.0,
        "Ambient_Humidity_percent": 50.0,
        "Combined_Temperature_C": 20.0,
        "Combined_Humidity_percent": 50.0,
        "DHT22_Temperature_C": 20.0,
        "DHT22_Humidity_percent": 50.0,
    })
    row[f"{family}_Temperature_C"] = 19.8
    row[f"{family}_Humidity_percent"] = 51.0
    row[f"{family}_Pressure_hPa"] = 1012.4
    row[f"{family}_Altitude_m"] = 7.1
    if family == "BME680":
        row["BME680_Gas_Resistance_ohm"] = 50000.0
    for slot in range(1, dht_count + 1):
        row[f"DHT22_{slot}_GPIO"] = (4, 27, 17)[slot - 1]
        row[f"DHT22_{slot}_Temperature_C"] = 19.0 + slot
        row[f"DHT22_{slot}_Humidity_percent"] = 49.0 + slot
    return pd.DataFrame([row], columns=columns)


class DynamicWeatherSchemaTests(unittest.TestCase):
    def test_accepts_current_bme280_with_zero_to_three_dhts(self):
        for count in range(4):
            source = weather_frame(count)
            payload = source.to_csv(index=False).encode()
            parsed = parse_weather_csv(payload, f"{count}-dht.csv")
            self.assertEqual(
                len(parsed.columns),
                len(WEATHER_COMMON_PREFIX + BME280_COLUMNS + WEATHER_COMMON_SUFFIX) + 3 * count,
            )
            self.assertNotIn("BME680_Gas_Resistance_ohm", parsed)

    def test_accepts_historical_bme680_and_preserves_gas(self):
        parsed = parse_weather_csv(weather_frame(2, "BME680").to_csv(index=False).encode(), "old.csv")
        self.assertEqual(parsed.loc[0, "BME680_Gas_Resistance_ohm"], 50000.0)
        self.assertNotIn("BME280_Temperature_C", parsed)

    def test_bme280_nan_values_and_missing_gas_are_preserved(self):
        source = weather_frame(2)
        source[BME280_COLUMNS] = np.nan
        parsed = parse_weather_csv(source.to_csv(index=False).encode(), "nan.csv")
        self.assertTrue(parsed[BME280_COLUMNS].isna().all().all())
        self.assertNotIn("BME680_Gas_Resistance_ohm", parsed)

    def test_schema_growth_preserves_old_master_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "all_data.csv"
            old = weather_frame(0, "BME680")
            old.to_csv(path, index=False)
            newer = weather_frame(2)
            newer["Timestamp"] = "2026-09-15T20:25:42Z"
            merge_weather_into_master(newer, path, "test")
            result = pd.read_csv(path)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o644)
            self.assertEqual(len(result), 2)
            self.assertIn("DHT22_2_GPIO", result)
            self.assertIn("BME280_Temperature_C", result)
            self.assertIn("BME680_Gas_Resistance_ohm", result)
            self.assertTrue(pd.isna(result.loc[0, "DHT22_2_GPIO"]))
            unchanged_mtime = path.stat().st_mtime_ns
            self.assertEqual(merge_weather_into_master(newer, path, "test"), 0)
            self.assertEqual(path.stat().st_mtime_ns, unchanged_mtime)

    def test_normalization_prefers_new_sensor_without_relabelling_history(self):
        old = weather_frame(2, "BME680")
        new = weather_frame(2, "BME280")
        both = pd.concat([old, new], ignore_index=True, sort=False)
        normalized = normalize_environmental_sensor_columns(both)
        np.testing.assert_allclose(normalized["Secondary_Pressure_hPa"], [1012.4, 1012.4])
        self.assertTrue(pd.isna(both.loc[0, "BME280_Pressure_hPa"]))

    def test_current_bme280_runs_actual_derive_and_plot_path(self):
        rows = []
        for index in range(6):
            row = weather_frame(2)
            row["Timestamp"] = pd.Timestamp("2026-09-18T12:00:00Z") + pd.Timedelta(minutes=index)
            rows.append(row)
        data = pd.concat(rows, ignore_index=True)
        data["Timestamp"] = pd.to_datetime(data["Timestamp"], utc=True)
        data = normalize_environmental_sensor_columns(data)
        flags = check_sensor_validity(data)
        derived = derive_metrics(data, flags)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plot.png"
            generate_plots(derived, pd.DataFrame(), str(output), "fixture", 0, flags)
            self.assertTrue(output.exists())

    def test_gpio_identity_survives_slot_swap(self):
        first = weather_frame(2)
        second = first.copy()
        second["Timestamp"] = "2026-09-15T20:25:42Z"
        second[["DHT22_1_GPIO", "DHT22_2_GPIO"]] = [27, 4]
        second[["DHT22_1_Temperature_C", "DHT22_2_Temperature_C"]] = [21.0, 20.0]
        traced = materialize_dht_gpio_traces(pd.concat([first, second], ignore_index=True))
        np.testing.assert_allclose(traced["DHT_GPIO_4_Temperature_C"], [20.0, 20.0])
        np.testing.assert_allclose(traced["DHT_GPIO_27_Temperature_C"], [21.0, 21.0])

    def test_latest_camera_thumbnail_is_generated_without_becoming_a_source(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            image_dir = Path(directory)
            Image.new("RGB", (4056, 3040), "green").save(
                image_dir / "20261003_120000.jpg", quality=90
            )
            self.assertTrue(save_latest_copy(str(image_dir)))
            thumbnail = image_dir / "latest_thumbnail.jpg"
            self.assertTrue((image_dir / "latest.jpg").exists())
            self.assertTrue(thumbnail.exists())
            with Image.open(thumbnail) as generated:
                self.assertLessEqual(generated.width, 960)
                self.assertLessEqual(generated.height, 720)


if __name__ == "__main__":
    unittest.main()
