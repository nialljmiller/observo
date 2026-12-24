"""prepare_forecast(): model pin, fallback order, and station gaps.

Runs the real module chain (weather_forcast, forecast_verification) against a
scratch directory; only the clock and, where stated, model outputs are patched.
"""
import json
import os
import shutil
import tempfile
import types
import unittest
from datetime import datetime, timezone
from unittest import mock

import numpy as np
import pandas as pd

import server_weather_processing as swp
from forecast_verification import pending_path
from test_weather_forecast import plausible_weather, with_station_gap
from weather_forcast import InsufficientForecastData, MAX_INPUT_GAP_FILL_MINUTES, WeatherForecaster

PIN_ACTIVE = datetime(2026, 11, 29, 2, 59, 59, tzinfo=timezone.utc)
PIN_EXPIRED = datetime(2026, 11, 29, 3, 0, tzinfo=timezone.utc)


def live_metrics(**combined):
    """7-day metrics; each model's temperature and humidity skill equal its combined skill."""
    return {"scopes": {"7_days": {"models": {
        name: {"count": 1500, "temperature_skill_vs_persistence": skill, "humidity_skill_vs_persistence": skill}
        for name, skill in combined.items()
    }}}}


# Live 7-day ranking: ridge best, then tree, then tcn; every model but
# persistence below the 0.98 limit.
LIVE_METRICS = live_metrics(ridge=0.65, tree=0.8, tcn=0.925, seasonal=0.96, persistence=1.0)
PATHS = {
    "MODEL_FILE": "model.pkl", "PREDICT_FILE": "predictions.csv",
    "FORECAST_ARCHIVE_FILE": "forecast_history.csv",
    "FORECAST_VERIFICATION_FILE": "forecast_verification.csv",
    "FORECAST_METRICS_FILE": "forecast_verification_metrics.json",
    "FORECAST_SKILL_PLOT": "skill.png", "FORECAST_SCATTER_PLOT": "scatter.png",
    "FORECAST_LEADERBOARD_PLOT": "leaderboard.png", "FORECAST_COVERAGE_PLOT": "coverage.png",
}


class PrepareForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weather = plausible_weather(days=4)
        trained = WeatherForecaster(data=cls.weather)
        trained.train_and_select(epochs=1)
        cls.model_directory = tempfile.TemporaryDirectory()
        cls.model_path = os.path.join(cls.model_directory.name, "model.pkl")
        trained.save_model(cls.model_path)
        cls.validation = trained.report["validation_score_relative_to_persistence"]
        cls.selected = trained.selected_model

    @classmethod
    def tearDownClass(cls):
        cls.model_directory.cleanup()

    def setUp(self):
        self.fresh_directory()

    def fresh_directory(self):
        """An empty scratch BASE_DIR holding only a fresh copy of the trained model."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = directory.name
        self.paths = {key: os.path.join(self.root, name) for key, name in PATHS.items()}
        shutil.copy(self.model_path, self.paths["MODEL_FILE"])  # new mtime: loaded, not retrained

    def run_forecast(self, weather, *, now=PIN_ACTIVE, metrics=LIVE_METRICS, broken=()):
        """prepare_forecast() on ``weather``; models in ``broken`` give +450 C."""
        if metrics is None:
            if os.path.exists(self.paths["FORECAST_METRICS_FILE"]):
                os.remove(self.paths["FORECAST_METRICS_FILE"])
        else:
            with open(self.paths["FORECAST_METRICS_FILE"], "w", encoding="utf-8") as handle:
                json.dump(metrics, handle)
        master = os.path.join(self.root, "all_data.csv")
        weather.to_csv(master, index=False)
        original = WeatherForecaster._predict_model

        def predict_model(forecaster, name, indices):
            changes = original(forecaster, name, indices)
            return changes + 450.0 if name in broken else changes

        with mock.patch.multiple(swp, **self.paths), \
                mock.patch.object(swp, "_utc_now", return_value=now), \
                mock.patch.object(WeatherForecaster, "_predict_model", predict_model), \
                self.assertLogs(level="INFO") as logs:
            result = swp.prepare_forecast(master)
        return result, "\n".join(logs.output)

    def published(self):
        if not os.path.exists(self.paths["PREDICT_FILE"]):
            return None
        return set(pd.read_csv(self.paths["PREDICT_FILE"])["Model"])

    def archived(self, issued):
        rows = pd.concat([pd.read_csv(path) for path in (
            self.paths["FORECAST_ARCHIVE_FILE"], pending_path(self.paths["FORECAST_ARCHIVE_FILE"]),
        ) if os.path.exists(path)])
        stamp = pd.Timestamp(issued).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        return set(rows.loc[rows["Issued_At"] == stamp, "Model"])

    # -- 1. pin ----------------------------------------------------------------

    def test_pin_publishes_tree_until_expiry_then_live_selection_resumes(self):
        result, logs = self.run_forecast(self.weather, now=PIN_ACTIVE)
        self.assertEqual(self.published(), {"tree"})
        self.assertEqual(set(result["Model"]), {"tree"})
        self.assertIn("pin active until 2026-11-29 03:00 UTC: tree preferred; the live selection would have chosen ridge", logs)
        self.assertIn("Publishing the tree forecast (pinned until 2026-11-29 03:00 UTC)", logs)
        for now in (PIN_EXPIRED, datetime(2026, 12, 5, tzinfo=timezone.utc)):
            _, logs = self.run_forecast(self.weather, now=now)
            self.assertEqual(self.published(), {"ridge"})
            self.assertNotIn("pin active", logs)
            self.assertIn("Publishing the ridge forecast (live 7-day winner, combined skill 0.650)", logs)

    def test_after_expiry_a_winner_not_below_098_still_gives_persistence(self):
        metrics = json.loads(json.dumps(LIVE_METRICS))
        for values in metrics["scopes"]["7_days"]["models"].values():
            values["temperature_skill_vs_persistence"] = values["humidity_skill_vs_persistence"] = 1.0
        self.run_forecast(self.weather, now=PIN_EXPIRED, metrics=metrics)
        self.assertEqual(self.published(), {"persistence"})

    # -- 2. fallback order -----------------------------------------------------

    def test_fallback_follows_live_ranking_then_seasonal_then_persistence(self):
        issued = self.weather["Timestamp"].max()
        everything = {"persistence", "seasonal", "ridge", "tree", "tcn"}
        for broken, expected in (
            ({"tree"}, "ridge"),                    # one guarded model implausible
            ({"tree", "ridge"}, "tcn"),             # two
            ({"tree", "ridge", "tcn"}, "seasonal"),  # all three
        ):
            with self.subTest(broken=sorted(broken)):
                self.fresh_directory()
                result, logs = self.run_forecast(self.weather, broken=broken)
                self.assertEqual(self.published(), {expected})
                self.assertEqual(set(result["Model"]), {expected})
                self.assertIn(f"Publishing the {expected} forecast, next in order of preference after: tree:", logs)
                # Each model is archived only if it produced a plausible forecast.
                self.assertEqual(self.archived(issued), everything - broken)

    def test_seasonal_with_missing_values_is_not_published(self):
        # No observations 24 hours before the forecast targets: seasonal has gaps.
        last = self.weather["Timestamp"].max()
        yesterday = (self.weather["Timestamp"] > last - pd.Timedelta(days=1)) & (
            self.weather["Timestamp"] <= last - pd.Timedelta(hours=19))
        weather = self.weather[~yesterday].reset_index(drop=True)
        _, logs = self.run_forecast(weather, broken={"ridge", "tree", "tcn"})
        self.assertEqual(self.published(), {"persistence"})
        self.assertIn("seasonal: forecast has missing values", logs)

    def test_without_live_ranking_fallback_uses_validation_scores(self):
        # Order after the pinned tree: learned models with a validation score below
        # the limit, best first; seasonal if its score is below the limit; persistence.
        limit = swp.LIVE_SKILL_LIMIT
        chain = [name for name in sorted(("ridge", "tcn"), key=lambda name: self.validation[name])
                 if self.validation[name] < limit]
        chain += (["seasonal"] if self.validation["seasonal"] < limit else []) + ["persistence"]
        self.run_forecast(self.weather, metrics=None, broken={"tree"})
        self.assertEqual(self.published(), {chain[0]})
        if chain[0] in ("ridge", "tcn"):
            self.run_forecast(self.weather, metrics=None, broken={"tree", chain[0]})
            self.assertEqual(self.published(), {chain[1]})

    def preference(self, metrics, now=PIN_ACTIVE, validation=None, selected="tcn"):
        if metrics is None:
            if os.path.exists(self.paths["FORECAST_METRICS_FILE"]):
                os.remove(self.paths["FORECAST_METRICS_FILE"])
        else:
            with open(self.paths["FORECAST_METRICS_FILE"], "w", encoding="utf-8") as handle:
                json.dump(metrics, handle)
        forecaster = types.SimpleNamespace(selected_model=selected, report={
            "validation_score_relative_to_persistence":
                validation or {"persistence": 1.0, "seasonal": 1.9, "ridge": 0.55, "tree": 0.6, "tcn": 0.5}})
        with mock.patch.multiple(swp, **self.paths), mock.patch.object(swp, "_utc_now", return_value=now), \
                mock.patch("logging.info"):
            return swp._forecast_preference(forecaster)[0]

    def test_models_not_better_than_persistence_come_after_it(self):
        cases = (
            # every live score below 0.98: ranking, then seasonal, then persistence
            (LIVE_METRICS, PIN_ACTIVE, ["tree", "ridge", "tcn", "seasonal", "persistence"]),
            # a ranked learned model at or above 0.98 is tried only after persistence
            (live_metrics(ridge=0.65, tree=0.8, tcn=1.25, seasonal=0.96, persistence=1.0), PIN_ACTIVE,
             ["tree", "ridge", "seasonal", "persistence", "tcn"]),
            # exactly 0.98 counts as not better
            (live_metrics(ridge=0.65, tree=0.8, tcn=0.98, seasonal=0.96, persistence=1.0), PIN_ACTIVE,
             ["tree", "ridge", "seasonal", "persistence", "tcn"]),
            # seasonal at or above 0.98 goes after persistence; the rest after it by skill
            (live_metrics(ridge=0.65, tree=0.8, tcn=1.25, seasonal=1.5, persistence=1.0), PIN_ACTIVE,
             ["tree", "ridge", "persistence", "tcn", "seasonal"]),
            # the pin keeps tree first even when its own live score is not better than persistence
            (live_metrics(ridge=0.65, tree=1.3, tcn=0.9, seasonal=1.5, persistence=1.0), PIN_ACTIVE,
             ["tree", "ridge", "tcn", "persistence", "seasonal"]),
            # after the pin the live winner leads and tree is moved after persistence
            (live_metrics(ridge=0.65, tree=1.3, tcn=0.9, seasonal=1.5, persistence=1.0), PIN_EXPIRED,
             ["ridge", "tcn", "persistence", "tree", "seasonal"]),
            # when even the winner is not better, persistence leads
            (live_metrics(ridge=1.1, tree=1.3, tcn=1.2, seasonal=1.5, persistence=1.0), PIN_EXPIRED,
             ["persistence", "ridge", "tcn", "tree", "seasonal"]),
        )
        for metrics, now, expected in cases:
            with self.subTest(metrics={k: v["temperature_skill_vs_persistence"]
                                       for k, v in metrics["scopes"]["7_days"]["models"].items()}, now=now):
                self.assertEqual(self.preference(metrics, now=now), expected)

    def test_models_without_enough_live_rows_keep_their_place_by_validation_score(self):
        metrics = live_metrics(ridge=0.65, tree=0.8, tcn=0.9, seasonal=0.96, persistence=1.0)
        metrics["scopes"]["7_days"]["models"]["tcn"]["count"] = 100  # not eligible
        self.assertEqual(self.preference(metrics), ["tree", "ridge", "tcn", "seasonal", "persistence"])
        # Without a live score seasonal is placed by its validation score (1.9 here): after persistence.
        metrics["scopes"]["7_days"]["models"]["seasonal"]["count"] = 100
        metrics["scopes"]["7_days"]["models"]["ridge"].update(
            temperature_skill_vs_persistence=1.2, humidity_skill_vs_persistence=1.2)
        self.assertEqual(self.preference(metrics), ["tree", "tcn", "persistence", "ridge", "seasonal"])
        # No live metrics at all: learned models by validation score, persistence, then seasonal (1.9).
        self.assertEqual(self.preference(None), ["tree", "tcn", "ridge", "persistence", "seasonal"])

    def test_models_without_live_score_use_validation_score_against_the_limit(self):
        validation = {"persistence": 1.0, "seasonal": 1.9, "ridge": 0.55, "tree": 0.6, "tcn": 1.1}
        self.assertEqual(self.preference(None, validation=validation),
                         ["tree", "ridge", "persistence", "tcn", "seasonal"])
        metrics = live_metrics(ridge=0.65, tree=0.8, tcn=0.9, seasonal=0.96, persistence=1.0)
        metrics["scopes"]["7_days"]["models"]["tcn"]["count"] = 100  # no live score; validation 1.1
        self.assertEqual(self.preference(metrics, validation=validation),
                         ["tree", "ridge", "seasonal", "persistence", "tcn"])
        # Seasonal without any score keeps its place before persistence.
        validation = {"persistence": 1.0, "ridge": 0.55, "tree": 0.6, "tcn": 0.5}
        self.assertEqual(self.preference(None, validation=validation),
                         ["tree", "tcn", "ridge", "seasonal", "persistence"])
        # A missing or malformed validation score is no score (it used to raise).
        validation = {"persistence": 1.0, "seasonal": 1.9, "ridge": 0.55, "tree": 0.6, "tcn": None}
        self.assertEqual(self.preference(None, now=PIN_EXPIRED, validation=validation, selected="tcn"),
                         ["tcn", "ridge", "tree", "persistence", "seasonal"])

    def test_non_finite_live_skills_are_ignored(self):
        nan, inf = float("nan"), float("inf")
        # ridge NaN: no live score, placed by its validation score (0.55).
        self.assertEqual(
            self.preference(live_metrics(ridge=nan, tree=0.8, tcn=0.5, seasonal=0.96, persistence=1.0), now=PIN_EXPIRED),
            ["tcn", "tree", "ridge", "seasonal", "persistence"])
        # tree infinite and listed first: the others are still sorted.
        self.assertEqual(
            self.preference(live_metrics(tree=inf, ridge=0.9, tcn=0.3, seasonal=1.5, persistence=1.0), now=PIN_EXPIRED),
            ["tcn", "ridge", "tree", "persistence", "seasonal"])
        # seasonal NaN: placed by its validation score (1.9), after persistence.
        order = self.preference(live_metrics(seasonal=nan, ridge=0.9, tree=0.8, tcn=0.7, persistence=1.0))
        self.assertEqual(order, ["tree", "tcn", "ridge", "persistence", "seasonal"])
        self.assertEqual(sorted(order), sorted(swp.FORECAST_MODELS))

    def test_error_in_the_model_order_falls_back_and_still_archives_everything(self):
        with mock.patch.object(swp, "_forecast_preference", side_effect=RuntimeError("bad order")):
            _, logs = self.run_forecast(self.weather)
        expected = list(dict.fromkeys([self.selected, "persistence"]))
        self.assertIn(f"Could not work out the forecast model order (bad order); trying {' then '.join(expected)}", logs)
        self.assertEqual(self.published(), {expected[0]})
        self.assertEqual(self.archived(self.weather["Timestamp"].max()),
                         {"persistence", "seasonal", "ridge", "tree", "tcn"})

    def test_training_failure_still_publishes_a_baseline_and_verifies(self):
        earlier = self.weather[self.weather["Timestamp"] <= self.weather["Timestamp"].max() - pd.Timedelta(hours=4)]
        self.run_forecast(earlier)
        for metrics, expected in ((LIVE_METRICS, "seasonal"),  # seasonal live 0.96
                                  (live_metrics(ridge=0.65, tree=0.8, tcn=0.9, seasonal=1.5, persistence=1.0),
                                   "persistence")):
            with self.subTest(expected=expected):
                os.remove(self.paths["MODEL_FILE"])  # forces training
                with mock.patch.object(WeatherForecaster, "train_and_select", side_effect=RuntimeError("training boom")):
                    result, logs = self.run_forecast(self.weather, metrics=metrics)
                shutil.copy(self.model_path, self.paths["MODEL_FILE"])
                self.assertIn("Forecast training failed: training boom", logs)
                self.assertEqual(self.published(), {expected})
                self.assertEqual(set(result["Model"]), {expected})
                self.assertIn("nothing archived for this issue", logs)
                self.assertEqual(self.archived(self.weather["Timestamp"].max()), set())
                self.assertRegex(logs, r"Forecast ledger updated: archived=0 newly_verified=\d+")
        verified = pd.read_csv(self.paths["FORECAST_VERIFICATION_FILE"])
        self.assertGreater(len(verified), 0)

    def test_forecaster_without_training_data_still_publishes_a_baseline(self):
        with mock.patch("weather_forcast.make_dataset", side_effect=InsufficientForecastData("too little data")):
            result, logs = self.run_forecast(self.weather)
        self.assertIn("Forecast unavailable: too little data", logs)
        self.assertEqual(self.published(), {"seasonal"})  # seasonal live 0.96, below the limit
        self.assertIn("Publishing the seasonal forecast (no usable forecast model; observations only)", logs)
        self.assertRegex(logs, r"Forecast ledger updated: archived=0 newly_verified=\d+")

    def test_ranked_model_at_or_above_098_is_published_only_after_persistence(self):
        # tcn produces a plausible forecast but is worse than persistence live.
        last = self.weather["Timestamp"].max()
        yesterday = (self.weather["Timestamp"] > last - pd.Timedelta(days=1)) & (
            self.weather["Timestamp"] <= last - pd.Timedelta(hours=19))
        weather = self.weather[~yesterday].reset_index(drop=True)  # seasonal has missing values
        metrics = live_metrics(ridge=0.65, tree=0.8, tcn=1.25, seasonal=0.96, persistence=1.0)
        _, logs = self.run_forecast(weather, metrics=metrics, broken={"tree", "ridge"})
        self.assertEqual(self.published(), {"persistence"})
        self.assertIn("seasonal: forecast has missing values", logs)
        self.assertIn("tcn", self.archived(last))  # still archived and verified as before

    def test_seasonal_at_or_above_098_is_published_only_after_persistence(self):
        metrics = live_metrics(ridge=0.65, tree=0.8, tcn=0.925, seasonal=1.5, persistence=1.0)
        _, logs = self.run_forecast(self.weather, metrics=metrics, broken={"tree", "ridge", "tcn"})
        self.assertEqual(self.published(), {"persistence"})
        self.assertIn("seasonal", self.archived(self.weather["Timestamp"].max()))

    # -- 3. station gaps at the end of the data -------------------------------

    def gap_case(self, minutes):
        """Issue once 4 h before the end, then once at the end after a station gap."""
        end = self.weather["Timestamp"].max()
        earlier = self.weather[self.weather["Timestamp"] <= end - pd.Timedelta(hours=4)]
        self.run_forecast(earlier)
        self.assertEqual(self.archived(earlier["Timestamp"].max()), {"persistence", "seasonal", "ridge", "tree", "tcn"})
        result, logs = self.run_forecast(with_station_gap(self.weather, minutes))
        verified = pd.read_csv(self.paths["FORECAST_VERIFICATION_FILE"])
        return result, logs, self.archived(end), verified

    def test_20_minute_gap_is_filled_and_everything_runs(self):
        result, logs, archived, verified = self.gap_case(20)
        self.assertEqual(self.published(), {"tree"})
        self.assertIn("filled by interpolation", logs)
        self.assertEqual(archived, {"persistence", "seasonal", "ridge", "tree", "tcn"})
        self.assertGreater(len(verified), 0)
        self.assertRegex(logs, r"Forecast ledger updated: archived=300 newly_verified=\d+")

    def test_1_hour_gap_is_filled_and_everything_runs(self):
        self.assertGreaterEqual(MAX_INPUT_GAP_FILL_MINUTES, 50)  # a 60-min outage of 5-min rows leaves 10 missing bins
        result, logs, archived, verified = self.gap_case(60)
        self.assertEqual(self.published(), {"tree"})
        self.assertEqual(archived, {"persistence", "seasonal", "ridge", "tree", "tcn"})
        self.assertGreater(len(verified), 0)

    def test_3_hour_gap_publishes_seasonal_archives_baselines_and_still_verifies(self):
        result, logs, archived, verified = self.gap_case(180)
        self.assertEqual(self.published(), {"seasonal"})
        self.assertEqual(set(result["Model"]), {"seasonal"})
        self.assertIn("tree: Latest 12-hour feature sequence is incomplete", logs)
        self.assertEqual(archived, {"persistence", "seasonal"})
        # Forecasts issued 4 h earlier matured and were verified in this run.
        self.assertGreater(len(verified), 0)
        self.assertRegex(logs, r"Forecast ledger updated: archived=120 newly_verified=[1-9]\d*")
        self.assertTrue(os.path.exists(self.paths["FORECAST_METRICS_FILE"]))

    def test_verification_runs_even_when_the_forecaster_cannot_be_built(self):
        self.run_forecast(self.weather[self.weather["Timestamp"] <= self.weather["Timestamp"].max() - pd.Timedelta(hours=4)])
        with mock.patch.object(swp, "WeatherForecaster", side_effect=RuntimeError("boom")):
            result, logs = self.run_forecast(self.weather)
        self.assertTrue(result.empty)
        self.assertIn("Forecast initialization failed: boom", logs)
        self.assertIn("No baseline forecast possible either: boom", logs)
        self.assertRegex(logs, r"Forecast ledger updated: archived=0 newly_verified=[1-9]\d*")


if __name__ == "__main__":
    unittest.main()
