"""Shadow forecasts: the learned models refitted on all data, for comparison only.

The live models (weather_forcast.train_and_select) are fitted on the oldest 70 %
of the record; the newest 30 % only validates and tests them. Here ridge, tree
and tcn are fitted on every sample instead. Their forecasts are archived and
verified next to the live ones, for the same issues, in SHADOW_DIR. Nothing on
the website, in the live ledgers or in the live model choice reads these files.

run() is called at the end of server_weather_processing.main(), after every
product has been written, and takes about 3 s. Training (about 8 minutes) is
done at most once a day by a separate low-priority process, so that it never
delays the website. Started as a program, this file prints the comparison:

    /opt/weather-station/.venv/bin/python forecast_shadow.py
"""
from __future__ import annotations

import copy
import fcntl
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from forecast_verification import archive_candidate_forecasts, verify_matured_forecasts
from weather_forcast import GpuThermalGuard, GpuUnsafe, WeatherForecaster, read_gpu_temperature

LOG = logging.getLogger(__name__)
SHADOW_DIR = Path("/home/nill/weather-forecast-shadow")
MODELS = ("ridge", "tree", "tcn")
# A subset of the 60 horizons, which keeps the files small (about 50 rows per issue).
HORIZONS = (5, 30, 60, 120, 180, 240, 300)
RETRAIN_SECONDS = 24 * 3600
RETRY_SECONDS = 3600  # between attempts to train, also after a failure
# The live models are retrained when 6 hours old; do not start just before that.
LIVE_RETRAIN_SOON_SECONDS = 5 * 3600


def _paths(directory):
    directory = Path(directory)
    return directory / "model.pkl", directory / "history.csv", directory / "verification.csv"


def train_full(live: WeatherForecaster) -> WeatherForecaster:
    """A forecaster like ``live`` whose learned models are fitted on every sample.

    Settings are those of train_and_select(). No sample is held out, so the tcn
    is trained for the number of epochs that was best in the live training, and
    the intervals are those of the live models.
    """
    shadow = copy.copy(live)
    shadow.models, shadow.loss_history = {}, []
    shadow.x_scaler, shadow.tab_scaler, shadow.y_scaler = StandardScaler(), StandardScaler(), StandardScaler()
    data = live.dataset
    x, y = shadow.tab_scaler.fit_transform(data.tabular), data.targets
    shadow.models["ridge"] = Ridge(alpha=10.0).fit(x, y)
    shadow.models["tree"] = MultiOutputRegressor(
        HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0)
    ).fit(x, y)
    history = live.report["tcn_loss_history"]
    epochs = min(history, key=lambda row: row["validation_loss"])["epoch"]
    everything = np.arange(len(y))
    check = everything[int(len(y) * 0.85):]  # only reported and used to stop early; also trained on
    guard = GpuThermalGuard(lambda: read_gpu_temperature(shadow.device)) if shadow.device.type == "cuda" else None
    shadow._fit_tcn(everything, check, epochs=epochs, guard=guard)
    shadow.report = {**live.report, "shadow_training_end": data.timestamps[-1].isoformat(),
                     "shadow_samples": len(y), "shadow_tcn_epochs": epochs}
    return shadow


def _renamed(frame, name):
    frame = frame[frame["Horizon_Minutes"].isin(HORIZONS)].copy()
    frame["Model"] = name
    return frame


def run(live, forecasts, published, master_file, live_model_file, directory=SHADOW_DIR, start=None):
    """Archive and verify one issue; start training when the shadow models are due."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model_file, history, verification = _paths(directory)
    shadow = None
    if model_file.exists():
        shadow = copy.copy(live)
        try:
            shadow.load_model(model_file)
        except Exception as exc:
            LOG.info("Shadow forecast models do not fit the current inputs: %s", exc)
            shadow = None
    issued = 0
    if shadow is not None and all(name in forecasts for name in MODELS + ("persistence",)) and published in forecasts:
        # Only complete issues are archived, so every comparison is paired.
        frames = [_renamed(forecasts[name], f"{name}_live") for name in MODELS]
        frames += [_renamed(shadow.predict(name), f"{name}_full") for name in MODELS]
        frames += [_renamed(forecasts["persistence"], "persistence"), _renamed(forecasts[published], "published")]
        issued = archive_candidate_forecasts(frames, history, training_end=shadow.report["shadow_training_end"])
    verified = verify_matured_forecasts(history, master_file, verification)
    LOG.info("Shadow forecasts: archived=%d newly_verified=%d", issued, verified)
    if training_due(shadow is not None, live_model_file, directory):
        (start or start_training)(master_file, live_model_file, directory)


def training_due(usable, live_model_file, directory) -> bool:
    now, model_file, lock = time.time(), _paths(directory)[0], Path(directory) / "train.lock"
    if usable and now - os.path.getmtime(model_file) < RETRAIN_SECONDS:
        return False
    if lock.exists() and now - os.path.getmtime(lock) < RETRY_SECONDS:
        return False
    return now - os.path.getmtime(live_model_file) < LIVE_RETRAIN_SOON_SECONDS


def start_training(master_file, live_model_file, directory):
    # Its own session: the watchdog's time limit for a processing run does not apply to it.
    subprocess.Popen(["nice", "-n", "15", sys.executable, os.path.abspath(__file__), "--train",
                      str(master_file), str(live_model_file), str(directory)],
                     stdin=subprocess.DEVNULL, start_new_session=True,
                     env={**os.environ, "OMP_NUM_THREADS": "4"})  # leave the other cores to the live run
    LOG.info("Shadow forecast training started in the background")


def train(master_file, live_model_file, directory) -> int:
    from weather_forcast import pick_device
    model_file = _paths(directory)[0]
    with open(Path(directory) / "train.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            LOG.info("Shadow forecast training is already running")
            return 0
        os.utime(lock.name)
        begun = time.monotonic()
        live = WeatherForecaster(master_file=str(master_file), device=pick_device())
        live.load_model(live_model_file)
        trained = train_full(live)
        temporary = model_file.with_name("new_model.pkl")
        trained.save_model(temporary)
        os.replace(temporary, model_file)
        LOG.info("Shadow forecast models trained on all %d samples in %.0f s",
                 trained.report["shadow_samples"], time.monotonic() - begun)
    return 0


def compare(verification, resamples=2000):
    """Paired comparison per quantity and horizon; one row each.

    The ratio is the error of the first model divided by that of the second
    (below 1: the first is better), with a 90 % interval from resampling whole
    Eastern days, because forecasts issued close together are not independent.
    """
    data = pd.read_csv(verification, usecols=[
        "Issued_At", "Horizon_Minutes", "Model", "Temperature_Absolute_Error_C", "Humidity_Absolute_Error_percent"])
    day = pd.to_datetime(data["Issued_At"], utc=True).dt.tz_convert("America/New_York").dt.date
    data["Day"] = day
    rng, rows = np.random.default_rng(0), []
    pairs = [(f"{m}_full", f"{m}_live") for m in MODELS] + [(f"{m}_full", "published") for m in MODELS]
    for column, label in (("Temperature_Absolute_Error_C", "temperature"),
                          ("Humidity_Absolute_Error_percent", "humidity")):
        table = data.pivot_table(index=["Day", "Issued_At"], columns=["Horizon_Minutes", "Model"], values=column)
        for horizon in HORIZONS:
            if horizon not in table.columns.get_level_values(0):
                continue
            errors = table[horizon].dropna()
            daily, count = errors.groupby(level="Day").sum(), len(errors)
            picks = rng.integers(0, len(daily), (resamples, len(daily)))
            for first, second in pairs:
                a, b = daily[first].to_numpy(), daily[second].to_numpy()
                ratios = a[picks].sum(1) / b[picks].sum(1)
                rows.append({"quantity": label, "minutes": horizon, "model": first, "against": second,
                             "error": a.sum() / count, "other_error": b.sum() / count, "ratio": a.sum() / b.sum(),
                             "low": np.quantile(ratios, 0.05), "high": np.quantile(ratios, 0.95),
                             "issues": count, "days": len(daily)})
    return pd.DataFrame(rows)


def main():
    if sys.argv[1:2] == ["--train"]:
        return train(*sys.argv[2:5])
    verification = _paths(SHADOW_DIR)[2]
    if not verification.exists():
        print("No verified shadow forecasts yet.")
        return 1
    result = compare(verification)
    print(result.round(3).to_string(index=False))
    print("\nratio below 1: the model trained on all data is better. low/high: 90 % interval over days; "
          "it means little with fewer than about 7 days.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
