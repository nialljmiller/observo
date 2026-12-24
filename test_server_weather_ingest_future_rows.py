"""Future-dated row guard in server_weather_ingest (MAX_FUTURE_SKEW).

All tests use synthetic data in a temporary directory.  The module-level path
constants and the server clock (``_server_utc_now``) are patched, so nothing
outside the temporary directory is read or written.
"""

import os
import re
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import server_weather_ingest as ingest
from weather_schema import (
    BME280_COLUMNS,
    SYSTEM_COLUMNS,
    SYSTEM_NUMERIC_COLUMNS,
    WEATHER_COMMON_PREFIX,
    WEATHER_COMMON_SUFFIX,
    repair_combined_sensor_values,
)

# Server clock for the tests: shortly after the real 2026-11-12T07:31:26 row
# whose spliced copy (dated 2026-12-01) reached all_system_data.csv.
NOW = pd.Timestamp("2026-11-12T08:00:00Z")
SPLICED = pd.Timestamp("2026-12-01T07:31:26Z")

WEATHER_UPLOAD_COLUMNS = WEATHER_COMMON_PREFIX + BME280_COLUMNS + WEATHER_COMMON_SUFFIX


def pi_text(ts: pd.Timestamp) -> str:
    """Timestamp text as the Pi writes it."""
    return ts.strftime("%Y-%m-%dT%H:%M:%S+00:00")


def canonical(ts: pd.Timestamp) -> str:
    """Timestamp text as the ingest writes it to the masters."""
    return ts.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def system_rows(timestamps, fmt=pi_text) -> pd.DataFrame:
    n = len(timestamps)
    return pd.DataFrame(
        {
            "Timestamp": [fmt(t) for t in timestamps],
            "CPU_Temperature_C": [39.125 + i for i in range(n)],
            "CPU_Usage_percent": [5.5 + i for i in range(n)],
            "Memory_Usage_percent": [43.5] * n,
            "Disk_Free_GB": [103.625] * n,
            "Pi_Throttled_Hex": ["0x50000"] * n,
        },
        columns=SYSTEM_COLUMNS,
    )


def weather_rows(timestamps, fmt=pi_text) -> pd.DataFrame:
    n = len(timestamps)
    values = {
        "Timestamp": [fmt(t) for t in timestamps],
        "Ambient_Temperature_C": [10.5 + i for i in range(n)],
        "Ambient_Humidity_percent": [60.0] * n,
        "Combined_Temperature_C": [10.25] * n,
        "Combined_Humidity_percent": [60.5] * n,
        "DHT22_Temperature_C": [10.0] * n,
        "DHT22_Humidity_percent": [60.0] * n,
        "BME280_Temperature_C": [10.5] * n,
        "BME280_Humidity_percent": [61.0] * n,
        "BME280_Pressure_hPa": [1010.25] * n,
        "BME280_Altitude_m": [30.5] * n,
        "Camera_Lux": [100.0] * n,
        "Camera_Lux_Age_s": [5.0] * n,
    }
    return pd.DataFrame(values, columns=WEATHER_UPLOAD_COLUMNS)


def minutes(m: float) -> pd.Timedelta:
    return pd.Timedelta(minutes=m)


class FutureRowGuardTests(unittest.TestCase):
    # Real rows already in the masters before each test.
    MASTER_TIMES = [NOW - minutes(50)]
    # Real rows in a normal upload; 07:31:26 is the row that was spliced.
    REAL_TIMES = [
        NOW - minutes(40),
        pd.Timestamp("2026-11-12T07:31:26Z"),
        NOW - minutes(20),
        NOW - minutes(10),
    ]

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.weather_upload = self.base / "weather_data.csv"
        self.system_upload = self.base / "system_usage.csv"
        self.weather_master = self.base / "all_data.csv"
        self.system_master = self.base / "all_system_data.csv"

        patcher = mock.patch.multiple(
            ingest,
            BASE_DIR=self.base,
            WEATHER_INCOMING_FILE=self.weather_upload,
            SYSTEM_INCOMING_FILE=self.system_upload,
            WEATHER_MASTER_FILE=self.weather_master,
            SYSTEM_MASTER_FILE=self.system_master,
            LOCK_FILE=self.base / ".server_weather_ingest.lock",
            _server_utc_now=lambda: NOW,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        weather_rows(self.MASTER_TIMES, canonical).to_csv(self.weather_master, index=False)
        system_rows(self.MASTER_TIMES, canonical).to_csv(self.system_master, index=False)

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def write_upload(path: Path, frame: pd.DataFrame) -> None:
        frame.to_csv(path, index=False)
        # read_stable_bytes defers files younger than MIN_INPUT_AGE_S.
        old = time.time() - 60
        os.utime(path, (old, old))

    def write_uploads(self, timestamps) -> None:
        self.write_upload(self.weather_upload, weather_rows(timestamps))
        self.write_upload(self.system_upload, system_rows(timestamps))

    def run_main(self):
        with self.assertLogs("weather_ingest", level="INFO") as captured:
            self.assertEqual(ingest.main(), 0)
        return captured.records

    @staticmethod
    def master_times(path: Path) -> list[str]:
        return pd.read_csv(path)["Timestamp"].tolist()

    @staticmethod
    def warnings(records):
        return [r.getMessage() for r in records if r.levelno >= 30]

    @staticmethod
    def messages(records):
        return [r.getMessage() for r in records]

    # -- tests -------------------------------------------------------------

    def test_one_future_row_is_dropped_and_rest_ingested(self):
        # Spliced copy of the 07:31:26 row placed where SCP splicing left it.
        times = self.REAL_TIMES[:2] + [SPLICED] + self.REAL_TIMES[2:]
        weather = weather_rows(times)
        system = system_rows(times)
        system.loc[2, "CPU_Temperature_C"] = 99.0  # distinguishable from the real row
        self.write_upload(self.weather_upload, weather)
        self.write_upload(self.system_upload, system)

        records = self.run_main()

        expected = [canonical(t) for t in self.MASTER_TIMES + self.REAL_TIMES]
        self.assertEqual(self.master_times(self.weather_master), expected)
        self.assertEqual(self.master_times(self.system_master), expected)

        real = pd.read_csv(self.system_master).set_index("Timestamp")
        self.assertEqual(
            real.loc["2026-11-12T07:31:26.000000Z", "CPU_Temperature_C"], 40.125
        )

        warnings = self.warnings(records)
        self.assertEqual(len(warnings), 2, warnings)
        for source, message in zip(("weather_data.csv", "system_usage.csv"), warnings):
            self.assertTrue(message.startswith(f"{source}: dropping 1 row(s) "), message)
            self.assertIn("ingesting the remaining 4 row(s)", message)
            self.assertIn("examples=['2026-12-01T07:31:26.000000Z']", message)
        self.assertIn(
            "Ingestion cycle complete: weather_new=4, system_new=4",
            self.messages(records),
        )

    def test_batch_entirely_in_future_leaves_masters_unchanged(self):
        future = [NOW + minutes(11), NOW + minutes(60), SPLICED] + [
            SPLICED + pd.Timedelta(days=d) for d in range(1, 5)
        ]
        self.write_uploads(future)
        before = {
            path: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in (self.weather_master, self.system_master)
        }

        records = self.run_main()

        for path, (content, mtime_ns) in before.items():
            self.assertEqual(path.read_bytes(), content, path.name)
            self.assertEqual(path.stat().st_mtime_ns, mtime_ns, path.name)

        warnings = self.warnings(records)
        self.assertEqual(len(warnings), 2, warnings)
        shown = [canonical(t) for t in sorted(future)[:5]]
        hidden = [canonical(t) for t in sorted(future)[5:]]
        for message in warnings:
            self.assertIn("dropping 7 row(s)", message)
            self.assertIn("ingesting the remaining 0 row(s)", message)
            examples = re.search(r"examples=\[(.*)\]$", message).group(1)
            self.assertEqual(examples, ", ".join(repr(t) for t in shown))
            for value in hidden:
                self.assertNotIn(value, message)
        self.assertIn(
            "Ingestion cycle complete: weather_new=0, system_new=0",
            self.messages(records),
        )

    def test_row_five_minutes_ahead_is_kept(self):
        times = self.REAL_TIMES + [NOW + minutes(5)]
        self.write_uploads(times)

        records = self.run_main()

        expected = [canonical(t) for t in self.MASTER_TIMES + times]
        self.assertEqual(self.master_times(self.weather_master), expected)
        self.assertEqual(self.master_times(self.system_master), expected)
        self.assertEqual(self.warnings(records), [])

    def test_normal_batch_is_ingested_unchanged(self):
        # One row already in the masters plus two new rows.
        times = self.MASTER_TIMES + self.REAL_TIMES[:2]
        self.write_uploads(times)

        # Reference: the same parse and merge steps without the guard, applied
        # to an identical copy of the masters.
        reference = self.base / "reference"
        reference.mkdir()
        shutil.copy2(self.weather_master, reference / "all_data.csv")
        shutil.copy2(self.system_master, reference / "all_system_data.csv")
        with self.assertLogs("weather_ingest", level="INFO"):
            weather = ingest.parse_weather_csv(
                self.weather_upload.read_bytes(), "weather_data.csv"
            )
            ingest.merge_weather_into_master(
                repair_combined_sensor_values(weather),
                reference / "all_data.csv",
                "weather_data.csv",
            )
            system = ingest.parse_canonical_csv(
                self.system_upload.read_bytes(),
                expected_columns=SYSTEM_COLUMNS,
                numeric_columns=SYSTEM_NUMERIC_COLUMNS,
                source_name="system_usage.csv",
            )
            ingest.merge_into_master(
                system,
                master_path=reference / "all_system_data.csv",
                expected_columns=SYSTEM_COLUMNS,
                source_name="system_usage.csv",
            )

        records = self.run_main()

        self.assertEqual(
            self.weather_master.read_bytes(), (reference / "all_data.csv").read_bytes()
        )
        self.assertEqual(
            self.system_master.read_bytes(),
            (reference / "all_system_data.csv").read_bytes(),
        )
        expected = [canonical(t) for t in times]
        self.assertEqual(self.master_times(self.system_master), expected)
        self.assertEqual(self.warnings(records), [])
        self.assertEqual(
            self.messages(records),
            [
                "weather_data.csv: weather master now has 3 rows; "
                "appended=2 schema_changed=False",
                "system_usage.csv: master now has 3 row(s); appended 2 new row(s); "
                "1 uploaded row(s) already present",
                "Ingestion cycle complete: weather_new=2, system_new=2",
            ],
        )

    def test_header_only_upload_takes_unchanged_path(self):
        self.write_uploads([])
        records = self.run_main()
        self.assertIn(
            "system_usage.csv: upload contains header only; nothing to ingest",
            self.messages(records),
        )
        self.assertEqual(self.warnings(records), [])

    def test_limit_is_strictly_more_than_max_skew(self):
        frame = pd.DataFrame(
            {
                "Timestamp": [
                    canonical(NOW + ingest.MAX_FUTURE_SKEW),
                    canonical(NOW + ingest.MAX_FUTURE_SKEW + pd.Timedelta(seconds=1)),
                ]
            }
        )
        with self.assertLogs("weather_ingest", level="WARNING"):
            kept = ingest.drop_future_rows(frame, "boundary.csv")
        self.assertEqual(kept["Timestamp"].tolist(), [canonical(NOW + minutes(10))])

    def test_dropped_row_is_ingested_once_it_is_no_longer_ahead(self):
        # The same upload is seen again later, as the Pi re-uploads its window.
        times = self.REAL_TIMES + [NOW + minutes(15)]
        self.write_uploads(times)

        self.run_main()
        self.assertNotIn(canonical(NOW + minutes(15)), self.master_times(self.system_master))

        with mock.patch.object(ingest, "_server_utc_now", lambda: NOW + minutes(20)):
            records = self.run_main()
        expected = [canonical(t) for t in self.MASTER_TIMES + times]
        self.assertEqual(self.master_times(self.weather_master), expected)
        self.assertEqual(self.master_times(self.system_master), expected)
        self.assertIn(
            "Ingestion cycle complete: weather_new=1, system_new=1",
            self.messages(records),
        )

    def test_real_clock_is_timezone_aware(self):
        real_now = pd.Timestamp.now(tz="UTC")
        frame = pd.DataFrame(
            {"Timestamp": [canonical(real_now), canonical(real_now + pd.Timedelta(days=1))]}
        )
        with mock.patch.object(ingest, "_server_utc_now", _REAL_SERVER_UTC_NOW):
            with self.assertLogs("weather_ingest", level="WARNING"):
                kept = ingest.drop_future_rows(frame, "real-clock.csv")
        self.assertEqual(kept["Timestamp"].tolist(), [canonical(real_now)])


# Captured at import time, before any test patches the module attribute.
_REAL_SERVER_UTC_NOW = ingest._server_utc_now


class EarlyRowGuardTests(FutureRowGuardTests):
    """Rows dated before MIN_VALID_TIMESTAMP (2026-08-09) are dropped."""

    def test_early_rows_are_dropped_and_rest_ingested(self):
        early = [pd.Timestamp("0001-01-01T06:19:35Z"), pd.Timestamp("2014-06-10T14:10:38Z")]
        times = self.REAL_TIMES[:1] + early + self.REAL_TIMES[1:]
        self.write_uploads(times)
        records = self.run_main()
        expected = [canonical(t) for t in self.MASTER_TIMES + self.REAL_TIMES]
        self.assertEqual(self.master_times(self.weather_master), expected)
        self.assertEqual(self.master_times(self.system_master), expected)
        warnings = self.warnings(records)
        self.assertEqual(len(warnings), 2, warnings)
        for source, message in zip(("weather_data.csv", "system_usage.csv"), warnings):
            self.assertTrue(message.startswith(f"{source}: dropping 2 row(s) dated before 2026-08-09T00:00:00Z"), message)
            self.assertIn("ingesting the remaining 4 row(s)", message)
        self.assertIn("Ingestion cycle complete: weather_new=4, system_new=4", self.messages(records))

    def test_batch_entirely_early_leaves_masters_unchanged(self):
        before = (self.weather_master.read_bytes(), self.system_master.read_bytes())
        self.write_uploads([pd.Timestamp("2009-02-11T18:32:00Z"), pd.Timestamp("2026-08-08T23:59:59Z")])
        records = self.run_main()
        self.assertEqual((self.weather_master.read_bytes(), self.system_master.read_bytes()), before)
        self.assertEqual(len(self.warnings(records)), 2)

    def test_boundary_is_inclusive(self):
        frame = pd.DataFrame({"Timestamp": [
            canonical(ingest.MIN_VALID_TIMESTAMP - pd.Timedelta(seconds=1)),
            canonical(ingest.MIN_VALID_TIMESTAMP),
        ]})
        with self.assertLogs("weather_ingest", level="WARNING"):
            kept = ingest.drop_early_rows(frame, "boundary.csv")
        self.assertEqual(kept["Timestamp"].tolist(), [canonical(ingest.MIN_VALID_TIMESTAMP)])


if __name__ == "__main__":
    unittest.main()
