"""forecast_shadow.py: training on all data, paired archive, isolation from the live forecast."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import forecast_shadow
import weather_forcast
import server_weather_processing as swp
from test_weather_forecast import plausible_weather
from weather_forcast import WeatherForecaster


def small_trees(**settings):
    return forecast_shadow_trees(**{**settings, "max_iter": 3})


forecast_shadow_trees = weather_forcast.HistGradientBoostingRegressor


class ForecastShadowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The number of boosting steps does not matter here and takes minutes.
        for module in (forecast_shadow, weather_forcast):
            patch = mock.patch.object(module, "HistGradientBoostingRegressor", small_trees)
            patch.start()
            cls.addClassCleanup(patch.stop)
        cls.weather = plausible_weather(days=4)
        cls.early = cls.weather[cls.weather["Timestamp"] <= cls.weather["Timestamp"].max() - pd.Timedelta(hours=1)]
        cls.live = WeatherForecaster(data=cls.early)
        cls.live.train_and_select(epochs=1)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.master = self.root / "all_data.csv"
        self.early.to_csv(self.master, index=False)
        self.live_model = self.root / "live.pkl"
        self.live.save_model(self.live_model)
        self.shadow = self.root / "shadow"
        self.forecasts = {name: self.live.predict(name) for name in swp.FORECAST_MODELS}

    def go(self, start=None):
        forecast_shadow.run(self.live, self.forecasts, "tree", self.master, self.live_model, self.shadow,
                            start=start or self.fail)

    def test_sequence_of_runs(self):
        before = self.live.predict("tree")
        self.go(start=forecast_shadow.train)  # nothing to issue yet; trains
        self.assertTrue((self.shadow / "model.pkl").exists())
        self.assertFalse((self.shadow / "history.csv").exists())
        self.go()
        self.weather.to_csv(self.master, index=False)  # one more hour observed
        self.go()
        checked = pd.read_csv(self.shadow / "verification.csv")
        self.assertEqual(set(checked["Model"]), {f"{m}_{k}" for m in forecast_shadow.MODELS for k in ("live", "full")}
                         | {"persistence", "published"})
        self.assertEqual(set(checked["Horizon_Minutes"]), {5, 30, 60})
        self.assertEqual(len(checked), 8 * 3)
        by = checked.set_index(["Model", "Horizon_Minutes"])["Predicted_Temperature_C"]
        self.assertAlmostEqual(by["tree_live", 60], by["published", 60])
        self.assertNotAlmostEqual(by["tree_full", 60], by["tree_live", 60], places=6)
        result = forecast_shadow.compare(self.shadow / "verification.csv", resamples=20)
        self.assertEqual(len(result), 2 * 3 * 6)
        self.assertTrue(np.isfinite(result["ratio"]).all())
        pd.testing.assert_frame_equal(before, self.live.predict("tree"))  # live models untouched

    def test_when_training_is_due(self):
        self.shadow.mkdir()
        model, lock, now = self.shadow / "model.pkl", self.shadow / "train.lock", time.time()
        due = lambda usable=True: forecast_shadow.training_due(usable, self.live_model, self.shadow)
        self.assertTrue(due(False))
        model.touch()
        self.assertFalse(due())
        self.assertTrue(due(False))  # the inputs changed
        os.utime(model, (now - 25 * 3600,) * 2)
        self.assertTrue(due())
        lock.touch()
        self.assertFalse(due())  # running, or tried within the hour
        os.utime(lock, (now - 2 * 3600,) * 2)
        self.assertTrue(due())
        os.utime(self.live_model, (now - 5.5 * 3600,) * 2)
        self.assertFalse(due())  # the live models are about to be retrained

    def test_all_samples_are_used(self):
        seen = []
        original = forecast_shadow.Ridge.fit
        with mock.patch.object(forecast_shadow.Ridge, "fit", autospec=True,
                               side_effect=lambda self, x, y: seen.append(len(x)) or original(self, x, y)):
            shadow = forecast_shadow.train_full(self.live)
        self.assertEqual(seen, [len(self.live.dataset.targets)])
        self.assertIsNot(shadow.models["tcn"], self.live.models["tcn"])
        self.assertEqual(self.live.tab_scaler.n_samples_seen_, int(len(self.live.dataset.targets) * 0.70))

    def test_failure_is_contained(self):
        with mock.patch.object(swp, "_latest_issue", (self.live, self.forecasts, "tree")), \
                mock.patch.object(forecast_shadow, "run", side_effect=RuntimeError("broken")), \
                self.assertLogs(level="WARNING") as logs:
            swp.run_shadow_forecasts()
        self.assertIn("Shadow forecasts failed: broken", logs.output[-1])


if __name__ == "__main__":
    unittest.main()
