import tempfile
import unittest
from pathlib import Path

import pandas as pd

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


if __name__ == "__main__":
    unittest.main()
