import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import forecast_verification
from forecast_verification import (
    archive_candidate_forecasts,
    generate_verification_products,
    verify_matured_forecasts,
)


class ForecastVerificationTests(unittest.TestCase):
    def test_archive_is_idempotent_and_verification_scores_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "history.csv"
            verified = root / "verified.csv"
            metrics = root / "metrics.json"
            issued = pd.Timestamp("2026-01-01T00:00:00Z")
            forecast = pd.DataFrame([{
                "Issued_At": issued, "Timestamp": issued + pd.Timedelta(minutes=10),
                "Horizon_Minutes": 10, "Model": "tree", "Validation_Score": .8,
                "Predicted_Temperature_C": 11.0, "Temperature_Lower_C": 9.0,
                "Temperature_Upper_C": 13.0, "Predicted_Humidity_percent": 52.0,
                "Humidity_Lower_percent": 45.0, "Humidity_Upper_percent": 60.0,
            }])
            self.assertEqual(archive_candidate_forecasts([forecast], archive), 1)
            self.assertEqual(archive_candidate_forecasts([forecast], archive), 0)
            weather = pd.DataFrame({
                "Timestamp": [issued + pd.Timedelta(minutes=10)],
                "DHT22_Temperature_C": [None], "DHT22_Humidity_percent": [None],
                "BME680_Temperature_C": [10.0], "BME680_Humidity_percent": [50.0],
            })
            self.assertEqual(verify_matured_forecasts(archive, weather, verified), 1)
            self.assertEqual(verify_matured_forecasts(archive, weather, verified), 0)
            result = pd.read_csv(verified).iloc[0]
            self.assertEqual(result.Temperature_Error_C, 1.0)
            self.assertEqual(result.Humidity_Error_percent, 2.0)
            self.assertEqual(result.Temperature_Interval_Hit, 1)
            output = generate_verification_products(
                verified, metrics, root / "skill.png", root / "scatter.png",
                root / "leaderboard.png", root / "coverage.png",
            )
            self.assertEqual(output["verified_forecasts"], 1)
            self.assertTrue((root / "skill.png").exists())
            self.assertTrue((root / "leaderboard.png").exists())
            self.assertTrue((root / "coverage.png").exists())

    def test_forecasts_without_a_value_are_not_scored(self):
        issued = pd.Timestamp("2026-01-01T00:00:00Z")
        targets = [issued + pd.Timedelta(minutes=m) for m in (60, 65)]

        def rows(model, temperatures, humidities):
            return pd.DataFrame([{
                "Issued_At": issued, "Timestamp": target, "Horizon_Minutes": 60 + 5 * i, "Model": model,
                "Validation_Score": 1.0, "Predicted_Temperature_C": t, "Temperature_Lower_C": t - 5,
                "Temperature_Upper_C": t + 5, "Predicted_Humidity_percent": h,
                "Humidity_Lower_percent": h - 20, "Humidity_Upper_percent": h + 20,
            } for i, (target, t, h) in enumerate(zip(targets, temperatures, humidities))])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, verified = root / "history.csv", root / "verified.csv"
            nan = float("nan")
            archive_candidate_forecasts([
                rows("persistence", [12.0, 20.0], [55.0, 90.0]), rows("seasonal", [11.0, nan], [52.0, nan]),
            ], archive)
            weather = pd.DataFrame({
                "Timestamp": targets, "DHT22_Temperature_C": [None] * 2, "DHT22_Humidity_percent": [None] * 2,
                "BME680_Temperature_C": [10.0, 10.0], "BME680_Humidity_percent": [50.0, 50.0],
            })
            self.assertEqual(verify_matured_forecasts(archive, weather, verified), 4)
            output = generate_verification_products(
                verified, root / "metrics.json", root / "skill.png", root / "scatter.png",
                root / "leaderboard.png", root / "coverage.png",
            )
            seasonal = output["scopes"]["all"]["models"]["seasonal"]
            self.assertEqual(seasonal["count"], 1)
            # Only the 60-minute pair counts: 1 C against 2 C, 2 % against 5 %.
            self.assertAlmostEqual(seasonal["temperature_skill_vs_persistence"], 0.5)
            self.assertAlmostEqual(seasonal["humidity_skill_vs_persistence"], 0.4)
            self.assertEqual(list(seasonal["horizons"]), ["60"])
            self.assertEqual(len(pd.read_csv(verified)), 4)


class ProductCacheTests(unittest.TestCase):
    """The products with the cache must equal a computation from the whole ledger."""
    MODELS = {"persistence": 0.0, "tree": 0.7, "ridge": -0.4}

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.archive, self.ledger = self.root / "history.csv", self.root / "ledger.csv"
        self.start = pd.Timestamp("2026-01-01T00:00:00Z")
        self.state = self.root / ".ledger.csv.cache.npz"
        self.rows = self.root / ".ledger.csv.cache.rows"

    def observations(self, minutes):
        n = minutes // 5 + 1
        return pd.DataFrame({
            "Timestamp": self.start + pd.to_timedelta([5 * i for i in range(n)], unit="min"),
            "BME680_Temperature_C": [10 + (i * 37 % 101) / 13 for i in range(n)],
            "BME680_Humidity_percent": [50 + (i * 53 % 97) / 7 for i in range(n)],
            "DHT22_Temperature_C": [None] * n, "DHT22_Humidity_percent": [None] * n,
        })

    def issue(self, minutes, verify=True):
        """One processing run ``minutes`` after the start: archive an issue, verify what is due."""
        issued = self.start + pd.Timedelta(minutes=minutes)
        frames = [pd.DataFrame([{
            "Issued_At": issued, "Timestamp": issued + pd.Timedelta(minutes=h), "Horizon_Minutes": h, "Model": model,
            "Validation_Score": .8, "Predicted_Temperature_C": 12 + shift + h / 90, "Temperature_Lower_C": 9 + shift,
            "Temperature_Upper_C": 15 + shift, "Predicted_Humidity_percent": 55 + shift + h / 70,
            "Humidity_Lower_percent": 50.0, "Humidity_Upper_percent": 60.0,
        } for h in (5, 60, 180)]) for model, shift in self.MODELS.items()]
        archive_candidate_forecasts(frames, self.archive)
        if verify:
            verify_matured_forecasts(self.archive, self.observations(minutes), self.ledger)

    def products(self, ledger=None):
        ledger = ledger or self.ledger
        # The two plots that both ways draw from the same recent rows are enough here.
        result = generate_verification_products(
            ledger, self.root / "m.json", self.root / "skill.png", self.root / "scatter.png")
        result.pop("generated_at")
        return result

    def check(self, whole_ledger_read):
        with self.assertLogs("forecast_verification", "INFO") as logs:
            forecast_verification.LOG.info("start")
            result = self.products()
        self.assertEqual(any("reading the whole ledger" in line for line in logs.output), whole_ledger_read, logs.output)
        copy = self.root / "copy.csv"
        copy.write_bytes(self.ledger.read_bytes())
        for path in self.root.glob(".copy.csv.cache.*"):
            path.unlink()
        self.assertEqual(result, self.products(copy))  # exact, including the last digit
        frame = forecast_verification._product_frame(self.ledger).sort_values(forecast_verification.KEYS)
        self.compare(result["scopes"]["all"], forecast_verification._scope_metrics(frame))
        return logs.output

    def compare(self, left, right):
        if isinstance(left, dict):
            self.assertEqual(list(left), list(right))
            for key in left:
                self.compare(left[key], right[key])
        elif isinstance(left, float):
            self.assertAlmostEqual(left, right, delta=1e-9 * max(1.0, abs(right)))
        else:
            self.assertEqual(left, right)

    def warmed_up(self):
        for minutes in range(0, 400, 20):
            self.issue(minutes)
        self.check(True)

    def test_normal_runs_continue_the_cache_and_a_restart_does_not_matter(self):
        self.warmed_up()
        for minutes in (400, 420, 440):
            self.issue(minutes)
            before = self.ledger.read_bytes()
            self.check(False)
            self.assertEqual(self.ledger.read_bytes(), before)  # the ledger is only read
        forecast_verification._ledger_before.clear()
        self.check(False)

    def test_30_day_window_moves_on_with_cached_rows(self):
        self.warmed_up()
        day = 1440
        self.issue(30 * day)
        self.check(False)
        self.issue(30 * day + 200)
        self.check(False)
        with open(self.root / "m.json", encoding="utf-8") as handle:
            scopes = json.load(handle)["scopes"]
        self.assertLess(scopes["30_days"]["models"]["tree"]["count"], scopes["all"]["models"]["tree"]["count"])

    def test_interrupted_runs(self):
        self.warmed_up()
        self.issue(400)                                  # died after the append, before the products
        forecast_verification._ledger_before.clear()
        self.issue(420)
        self.check(True)
        with self.rows.open("ab") as handle:             # died between the rows file and the state
            handle.write(b"surplus")
        self.issue(440)
        self.check(False)
        complete = self.ledger.read_bytes()              # died in the middle of a ledger append
        self.ledger.write_bytes(complete[:-40])
        forecast_verification._ledger_before.clear()
        self.issue(460)
        self.check(True)

    def test_damaged_or_missing_cache_is_rebuilt(self):
        self.warmed_up()
        for damage in (
            lambda: self.state.unlink(), lambda: self.rows.unlink(),
            lambda: self.state.write_bytes(b""), lambda: self.state.write_bytes(self.state.read_bytes()[:300]),
            lambda: self.rows.write_bytes(self.rows.read_bytes()[:-1]),
            lambda: self.rows.write_bytes(b"\xff" + self.rows.read_bytes()[1:]),
        ):
            damage()
            self.check(True)
            self.check(False)

    def corrected(self):
        """The ledger with one old error value changed to another of the same length."""
        lines = self.ledger.read_bytes().split(b"\n")
        fields = lines[4].split(b",")
        fields[17] = b"9" + fields[17][1:]
        self.assertNotEqual(b",".join(fields), lines[4])
        lines[4] = b",".join(fields)
        return b"\n".join(lines)

    def test_corrected_and_removed_rows_are_noticed(self):
        self.warmed_up()
        self.ledger.write_bytes(self.corrected())
        os.utime(self.ledger, ns=(1, 1))
        self.issue(400)
        self.check(True)
        lines = self.ledger.read_bytes().splitlines(True)
        self.ledger.write_bytes(b"".join(lines[:5] + lines[8:]))
        self.check(True)

    def test_daily_rebuild_finds_a_change_that_kept_size_and_time(self):
        tail = mock.patch.object(forecast_verification, "_TAIL_CHECK", 100)  # the test ledger is small
        tail.start()
        self.addCleanup(tail.stop)
        self.warmed_up()
        stat = self.ledger.stat()
        self.ledger.write_bytes(self.corrected())
        os.utime(self.ledger, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        with mock.patch.object(forecast_verification, "CACHE_MAX_AGE", pd.Timedelta(0)):
            logs = self.check(True)
        self.assertTrue(any("differed from the ledger" in line for line in logs), logs)

    def test_unwritable_cache_does_not_stop_the_products(self):
        self.warmed_up()
        self.issue(400)
        with mock.patch.object(forecast_verification, "_save_cache", side_effect=OSError("disk full")):
            self.check(False)
        self.issue(420)
        self.check(True)


if __name__ == "__main__":
    unittest.main()
