#!/usr/bin/env python3
"""Validated direct multi-horizon weather forecasting.

The forecaster predicts temperature and relative-humidity changes every five
minutes through +5 hours. Persistence, same-time-yesterday, Ridge, boosted trees,
and a compact temporal convolutional network (TCN) are evaluated on strictly
later data.  Only a model that beats persistence is promoted; otherwise the
honest persistence forecast remains in service.

The TCN trains on the GPU when PyTorch can use it and its temperature can be
read.  Training pauses while the card is too hot and carries on once it cools;
if it stays hot, the TCN is trained again on the CPU.
"""

from __future__ import annotations

import json
import logging
import math
import os
import pickle
import time
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from weather_schema import repair_combined_sensor_values

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

RESAMPLE_MINUTES = 5
HISTORY_HOURS = 12
FORECAST_MINUTES = tuple(range(RESAMPLE_MINUTES, 5 * 60 + 1, RESAMPLE_MINUTES))
HORIZON_STEPS = tuple(m // RESAMPLE_MINUTES for m in FORECAST_MINUTES)
N_HORIZONS = len(HORIZON_STEPS)
SEQUENCE_LENGTH = HISTORY_HOURS * 60 // RESAMPLE_MINUTES
SCHEMA_VERSION = 7

TARGET_NAMES = tuple(
    [f"temperature_change_{m}min" for m in FORECAST_MINUTES]
    + [f"humidity_change_{m}min" for m in FORECAST_MINUTES]
)

RAW_FEATURES = [
    "Combined_Temperature_C", "Combined_Humidity_percent",
    "Secondary_Temperature_C", "Secondary_Humidity_percent",
    "Secondary_Pressure_hPa", "Camera_Lux",
]


GPU_PAUSE_TEMP_C = 80        # the GTX 970 aims to hold 79 C under load; it throttles at 91 C
GPU_RESUME_TEMP_C = 70       # the gap stops training flicking between paused and running
GPU_CHECK_SECONDS = 0.5      # while training; the card can warm ~10 C in 2 s under load
GPU_COOL_POLL_SECONDS = 10   # how often it is read while paused
GPU_MAX_PAUSE_SECONDS = 300  # then retrain on the CPU; the watchdog stops processing at 30 min


class InsufficientForecastData(ValueError):
    pass


class GpuUnsafe(RuntimeError):
    """The GPU stayed too hot, or its temperature could not be read."""


def read_gpu_temperature(device=None) -> int:
    return int(torch.cuda.temperature(device))


def pick_device():
    """Use the GPU when PyTorch can drive it and its temperature can be read."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    device = torch.device("cuda")
    try:
        read_gpu_temperature(device)
    except Exception as exc:
        logging.warning("GPU temperature unreadable (%s); forecasting on the CPU", exc)
        return torch.device("cpu")
    return device


class GpuThermalGuard:
    """Pause training while the GPU is too hot, and let it carry on once cool."""

    def __init__(self, read_temp, pause_at=GPU_PAUSE_TEMP_C, resume_at=GPU_RESUME_TEMP_C,
                 max_pause=GPU_MAX_PAUSE_SECONDS, sleep=time.sleep, clock=time.monotonic):
        self.read_temp, self.sleep, self.clock = read_temp, sleep, clock
        self.pause_at, self.resume_at, self.max_pause = pause_at, resume_at, max_pause
        self.next_check = -math.inf
        self.peak_c, self.pauses, self.paused_seconds = None, 0, 0.0

    def _read(self):
        try:
            temp = int(self.read_temp())
        except Exception as exc:
            raise GpuUnsafe(f"GPU temperature unreadable: {exc}") from exc
        self.peak_c = temp if self.peak_c is None else max(self.peak_c, temp)
        return temp

    def check(self):
        """Call between batches. Returns at once unless a reading is due and too hot."""
        if self.clock() < self.next_check:
            return
        temp = self._read()
        if temp >= self.pause_at:
            self.pauses += 1
            logging.warning("GPU at %d C; pausing forecast training until it cools to %d C", temp, self.resume_at)
            started = self.clock()
            while temp > self.resume_at:
                if self.paused_seconds + self.clock() - started >= self.max_pause:
                    self.paused_seconds += self.clock() - started
                    raise GpuUnsafe(f"GPU still {temp} C after {self.paused_seconds:.0f} s of pausing")
                self.sleep(GPU_COOL_POLL_SECONDS)
                temp = self._read()
            self.paused_seconds += self.clock() - started
            logging.info("GPU cooled to %d C; resuming forecast training", temp)
        self.next_check = self.clock() + GPU_CHECK_SECONDS

    def stats(self):
        return {"peak_gpu_temp_c": self.peak_c, "thermal_pauses": self.pauses,
                "paused_seconds": round(self.paused_seconds, 1)}


@dataclass
class ForecastDataset:
    timestamps: pd.DatetimeIndex
    sequences: np.ndarray
    tabular: np.ndarray
    targets: np.ndarray
    current: np.ndarray
    feature_names: list[str]


class _TCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float):
        super().__init__()
        padding = dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=padding, dilation=dilation),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(channels, channels, 3, padding=padding, dilation=dilation),
            nn.ReLU(), nn.Dropout(dropout),
        )

    def forward(self, x):
        y = self.net(x)
        return x + y[..., : x.shape[-1]]


class TemporalConvNet(nn.Module):
    def __init__(self, input_features: int, channels: int = 48, dropout: float = 0.15):
        super().__init__()
        self.input = nn.Conv1d(input_features, channels, 1)
        self.blocks = nn.Sequential(*[
            _TCNBlock(channels, dilation, dropout) for dilation in (1, 2, 4, 8)
        ])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(channels, 32),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, len(TARGET_NAMES)),
        )

    def forward(self, x):
        return self.head(self.blocks(self.input(x.transpose(1, 2))))


def _dew_point(temp, rh):
    rh = np.clip(rh, 0.1, 100.0)
    gamma = np.log(rh / 100.0) + 17.62 * temp / (243.12 + temp)
    return 243.12 * gamma / (17.62 - gamma)


def build_feature_frame(source) -> pd.DataFrame:
    """Create causal five-minute features from a CSV path or DataFrame."""
    raw = pd.read_csv(source, on_bad_lines="warn") if isinstance(source, (str, os.PathLike)) else source.copy()
    if "Timestamp" not in raw:
        raise ValueError("Weather data has no Timestamp column")
    raw["Timestamp"] = pd.to_datetime(raw["Timestamp"], errors="coerce", utc=True)
    raw = raw.dropna(subset=["Timestamp"]).sort_values("Timestamp")
    raw = repair_combined_sensor_values(raw)
    # Optional sensors may disappear for hours or entire hardware eras. Reindex
    # rather than rejecting their absent columns, and give every optional input
    # an explicit availability channel so zero-filled values are unambiguous.
    numeric = raw.reindex(columns=RAW_FEATURES).apply(pd.to_numeric, errors="coerce")
    numeric.index = pd.DatetimeIndex(raw["Timestamp"])
    frame = numeric.resample(f"{RESAMPLE_MINUTES}min").mean()
    frame = frame.ffill(limit=2)

    target_columns = ["Combined_Temperature_C", "Combined_Humidity_percent"]
    for column in target_columns:
        if not frame[column].notna().any():
            raise InsufficientForecastData(f"No available {column} observations")

    optional = [column for column in RAW_FEATURES if column not in target_columns]
    for column in optional:
        frame[f"{column}_Available"] = frame[column].notna().astype(float)
        frame[column] = frame[column].fillna(0.0)

    t = frame["Combined_Temperature_C"]
    rh = frame["Combined_Humidity_percent"]
    pressure = frame["Secondary_Pressure_hPa"]
    frame["Dew_Point_C"] = _dew_point(t, rh)
    frame["VPD_kPa"] = 0.6108 * np.exp(17.27 * t / (t + 237.3)) * (1 - rh / 100)
    frame["Pressure_Change_1h_hPa"] = pressure.diff(12)
    frame["Pressure_Change_3h_hPa"] = pressure.diff(36)
    frame["Temperature_Change_1h_C"] = t.diff(12)
    frame["Humidity_Change_1h_pct"] = rh.diff(12)

    local = frame.index.tz_convert("America/New_York")
    minute = local.hour * 60 + local.minute
    frame["Time_Sin"] = np.sin(2 * np.pi * minute / 1440)
    frame["Time_Cos"] = np.cos(2 * np.pi * minute / 1440)
    day = local.dayofyear
    frame["Year_Sin"] = np.sin(2 * np.pi * day / 365.2425)
    frame["Year_Cos"] = np.cos(2 * np.pi * day / 365.2425)
    frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    # Engineered features that depend on an unavailable optional sensor are
    # neutral values; their corresponding availability channel remains zero.
    for column in ["Pressure_Change_1h_hPa", "Pressure_Change_3h_hPa"]:
        frame[column] = frame[column].fillna(0.0)
    return frame


def _tabular_summary(sequence: np.ndarray) -> np.ndarray:
    """Compact causal representation for non-neural comparison models."""
    parts = [sequence[-1]]
    for lag in (12, 36, 72, 143):
        parts.append(sequence[-1] - sequence[-1 - min(lag, len(sequence) - 1)])
    for window in (12, 36, 72, 144):
        block = sequence[-min(window, len(sequence)):]
        parts.extend([np.nanmean(block, axis=0), np.nanstd(block, axis=0)])
    return np.concatenate(parts)


def make_dataset(frame: pd.DataFrame) -> ForecastDataset:
    feature_names = list(frame.columns)
    values = frame.to_numpy(dtype=np.float32)
    t_idx = feature_names.index("Combined_Temperature_C")
    h_idx = feature_names.index("Combined_Humidity_percent")
    max_h = max(HORIZON_STEPS)
    seqs, tabs, targets, currents, stamps = [], [], [], [], []
    for end in range(SEQUENCE_LENGTH - 1, len(frame) - max_h):
        seq = values[end - SEQUENCE_LENGTH + 1:end + 1]
        future_t = [values[end + step, t_idx] for step in HORIZON_STEPS]
        future_h = [values[end + step, h_idx] for step in HORIZON_STEPS]
        current = np.array([values[end, t_idx], values[end, h_idx]], dtype=np.float32)
        target = np.array(
            [v - current[0] for v in future_t] + [v - current[1] for v in future_h],
            dtype=np.float32,
        )
        if np.isfinite(seq).all() and np.isfinite(target).all():
            seqs.append(seq); tabs.append(_tabular_summary(seq))
            targets.append(target); currents.append(current); stamps.append(frame.index[end])
    if not seqs:
        raise InsufficientForecastData("No complete 12-hour sequences with 5-hour targets")
    return ForecastDataset(
        pd.DatetimeIndex(stamps), np.asarray(seqs), np.asarray(tabs),
        np.asarray(targets), np.asarray(currents), feature_names,
    )


def chronological_splits(n: int):
    train_end, val_end = int(n * 0.70), int(n * 0.85)
    train = np.arange(0, train_end)
    val = np.arange(train_end, val_end)
    test = np.arange(val_end, n)
    if min(len(train), len(val), len(test)) < 5:
        raise InsufficientForecastData(
            "Need at least five samples in each chronological split"
        )
    return train, val, test


def metric_report(actual, predicted):
    error = np.asarray(predicted) - np.asarray(actual)
    report_indices = [FORECAST_MINUTES.index(m) for m in (10, 60, 180, 300)]
    indices = report_indices + [i + N_HORIZONS for i in report_indices]
    return {
        TARGET_NAMES[i]: {
            "mae": float(np.mean(np.abs(error[:, i]))),
            "rmse": float(np.sqrt(np.mean(error[:, i] ** 2))),
            "bias": float(np.mean(error[:, i])),
        }
        for i in indices
    }


class WeatherForecaster:
    """Train, select, save, and run direct multi-horizon forecast models."""

    def __init__(self, master_file=None, data=None, device=None, **_ignored):
        self.master_file = master_file
        self.device = device or torch.device("cpu")
        self.frame = build_feature_frame(data if data is not None else master_file)
        self.dataset = make_dataset(self.frame)
        self.feature_names = self.dataset.feature_names
        self.models = {}
        self.report = {}
        self.selected_model = "persistence"
        self.residual_quantiles = None
        self.model_residual_quantiles = {}
        self.loss_history = []
        self.x_scaler = StandardScaler()
        self.tab_scaler = StandardScaler()
        self.y_scaler = StandardScaler()

    def _fit_tcn(self, train, val, epochs=40, guard=None):
        # Read the GPU temperature before anything is sent to the card.
        if guard is not None: guard.check()
        x_train = self.dataset.sequences[train]
        n, steps, features = x_train.shape
        self.x_scaler.fit(x_train.reshape(-1, features))
        self.y_scaler.fit(self.dataset.targets[train])
        scale_x = lambda x: self.x_scaler.transform(x.reshape(-1, features)).reshape(x.shape).astype(np.float32)
        tx = torch.tensor(scale_x(x_train)); ty = torch.tensor(self.y_scaler.transform(self.dataset.targets[train]).astype(np.float32))
        vx = torch.tensor(scale_x(self.dataset.sequences[val])); vy = torch.tensor(self.y_scaler.transform(self.dataset.targets[val]).astype(np.float32))
        model = TemporalConvNet(features).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.HuberLoss(delta=1.0)
        loader = DataLoader(TensorDataset(tx, ty), batch_size=min(128, len(tx)), shuffle=True)
        best, best_state, patience = math.inf, None, 8
        for _epoch in range(int(epochs)):
            model.train()
            train_total, train_batches = 0.0, 0
            for bx, by in loader:
                if guard is not None: guard.check()
                optimizer.zero_grad(); loss = loss_fn(model(bx.to(self.device)), by.to(self.device))
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
                train_total += loss.item(); train_batches += 1
            model.eval()
            with torch.no_grad():
                score = loss_fn(model(vx.to(self.device)), vy.to(self.device)).item()
            self.loss_history.append({
                "epoch": _epoch + 1,
                "training_loss": train_total / max(train_batches, 1),
                "validation_loss": score,
            })
            if score < best - 1e-5:
                best, patience = score, 8
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience -= 1
                if patience == 0: break
        model.load_state_dict(best_state); self.models["tcn"] = model

    def _predict_model(self, name, indices):
        if name == "persistence": return np.zeros_like(self.dataset.targets[indices])
        if name == "seasonal":
            # The engineered clock features help learned models; this explicit
            # baseline uses the closest sample 24 hours earlier when available.
            out = np.zeros_like(self.dataset.targets[indices])
            lookup = {t: i for i, t in enumerate(self.dataset.timestamps)}
            for row, idx in enumerate(indices):
                prior = lookup.get(self.dataset.timestamps[idx] - pd.Timedelta(days=1))
                if prior is not None:
                    now = self.dataset.current[idx]
                    prior_future = self.dataset.targets[prior] + np.r_[np.repeat(self.dataset.current[prior,0],N_HORIZONS), np.repeat(self.dataset.current[prior,1],N_HORIZONS)]
                    out[row] = prior_future - np.r_[np.repeat(now[0],N_HORIZONS), np.repeat(now[1],N_HORIZONS)]
            return out
        if name in ("ridge", "tree"):
            x = self.tab_scaler.transform(self.dataset.tabular[indices])
            return self.models[name].predict(x)
        if name == "tcn":
            x = self.dataset.sequences[indices]; f = x.shape[-1]
            x = self.x_scaler.transform(x.reshape(-1, f)).reshape(x.shape).astype(np.float32)
            self.models[name].eval()
            with torch.no_grad(): scaled = self.models[name](torch.tensor(x).to(self.device)).cpu().numpy()
            return self.y_scaler.inverse_transform(scaled)
        raise KeyError(name)

    def train_and_select(self, epochs=40):
        train, val, test = chronological_splits(len(self.dataset.targets))
        self.tab_scaler.fit(self.dataset.tabular[train])
        x_train = self.tab_scaler.transform(self.dataset.tabular[train])
        y_train = self.dataset.targets[train]
        self.models["ridge"] = Ridge(alpha=10.0).fit(x_train, y_train)
        self.models["tree"] = MultiOutputRegressor(
            HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0)
        ).fit(x_train, y_train)
        guard = GpuThermalGuard(lambda: read_gpu_temperature(self.device)) if self.device.type == "cuda" else None
        try:
            self._fit_tcn(train, val, epochs=epochs, guard=guard)
            hardware = {"device": f"GPU ({torch.cuda.get_device_name(self.device)})" if guard else "CPU"}
        except GpuUnsafe as exc:
            # Start again on the CPU: the optimizer's state lives on the GPU.
            logging.warning("%s; training the TCN on the CPU instead", exc)
            hardware = {"device": "CPU", "gpu_fallback_reason": str(exc)}
            self.device, self.loss_history = torch.device("cpu"), []
            self._fit_tcn(train, val, epochs=epochs)
        if guard is not None:
            hardware.update(guard.stats(), pause_at_c=guard.pause_at, resume_at_c=guard.resume_at)

        persistence = self._predict_model("persistence", val)
        base_mae = np.mean(np.abs(persistence - self.dataset.targets[val]), axis=0)
        scores = {}
        for name in ("persistence", "seasonal", "ridge", "tree", "tcn"):
            pred = self._predict_model(name, val)
            scores[name] = float(np.mean(np.mean(np.abs(pred - self.dataset.targets[val]), axis=0) / np.maximum(base_mae, 1e-6)))
        winner = min(scores, key=scores.get)
        self.selected_model = winner if scores[winner] < 0.98 else "persistence"
        test_metrics_by_model = {}
        for name in ("persistence", "seasonal", "ridge", "tree", "tcn"):
            candidate_pred = self._predict_model(name, test)
            candidate_residual = self.dataset.targets[test] - candidate_pred
            radius = np.quantile(np.abs(candidate_residual), 0.80, axis=0)
            self.model_residual_quantiles[name] = np.vstack((-radius, radius))
            test_metrics_by_model[name] = metric_report(
                self.dataset.targets[test], candidate_pred
            )
        self.residual_quantiles = self.model_residual_quantiles[self.selected_model]
        self.report = {
            "schema_version": SCHEMA_VERSION, "selected_model": self.selected_model,
            "validation_score_relative_to_persistence": scores,
            "test_metrics": test_metrics_by_model[self.selected_model],
            "test_metrics_by_model": test_metrics_by_model,
            "training_start": self.dataset.timestamps[train[0]].isoformat(),
            "test_end": self.dataset.timestamps[test[-1]].isoformat(),
            "sample_counts": {"train": len(train), "validation": len(val), "test": len(test)},
            "dataset_span_hours": float(
                (self.frame.index.max() - self.frame.index.min()).total_seconds() / 3600
            ),
            "maturity": "preliminary" if (
                self.frame.index.max() - self.frame.index.min()
            ) < pd.Timedelta(days=30) else "established",
            "validation_note": (
                "Early estimates use overlapping chronological windows and can be optimistic. "
                "Treat them as experimental until several weeks of weather are represented."
            ),
            "tcn_loss_history": self.loss_history,
            "training_hardware": hardware,
        }
        return self.report

    def predict(self, model_name=None):
        model_name = model_name or self.selected_model
        end = len(self.frame) - 1
        seq = self.frame.iloc[end-SEQUENCE_LENGTH+1:end+1].to_numpy(dtype=np.float32)
        if len(seq) != SEQUENCE_LENGTH or not np.isfinite(seq).all():
            raise InsufficientForecastData("Latest 12-hour feature sequence is incomplete")
        temp = float(self.frame["Combined_Temperature_C"].iloc[-1]); hum = float(self.frame["Combined_Humidity_percent"].iloc[-1])
        if model_name == "seasonal":
            changes = np.zeros(len(TARGET_NAMES), dtype=np.float32)
            issued = self.frame.index[-1]
            for i, minutes in enumerate(FORECAST_MINUTES):
                comparison_time = issued - pd.Timedelta(days=1) + pd.Timedelta(minutes=minutes)
                if comparison_time in self.frame.index:
                    changes[i] = self.frame.at[comparison_time, "Combined_Temperature_C"] - temp
                    changes[i + N_HORIZONS] = self.frame.at[comparison_time, "Combined_Humidity_percent"] - hum
        else:
            temporary = ForecastDataset(pd.DatetimeIndex([self.frame.index[-1]]), seq[None], _tabular_summary(seq)[None], np.zeros((1,len(TARGET_NAMES))), np.array([[temp,hum]]), self.feature_names)
            original = self.dataset; self.dataset = temporary
            try: changes = self._predict_model(model_name, np.array([0]))[0]
            finally: self.dataset = original
        intervals = self.model_residual_quantiles.get(model_name, self.residual_quantiles)
        low_delta, high_delta = intervals if intervals is not None else (np.zeros(len(TARGET_NAMES)), np.zeros(len(TARGET_NAMES)))
        rows=[]; issued=self.frame.index[-1]
        for i, minutes in enumerate(FORECAST_MINUTES):
            rows.append({
                "Issued_At": issued, "Timestamp": issued + pd.Timedelta(minutes=minutes),
                "Horizon_Minutes": minutes, "Horizon_Hours": minutes / 60.0,
                "Predicted_Temperature_C": temp + changes[i],
                "Temperature_Lower_C": temp + changes[i] + low_delta[i],
                "Temperature_Upper_C": temp + changes[i] + high_delta[i],
                "Predicted_Humidity_percent": float(np.clip(hum + changes[i+N_HORIZONS], 0, 100)),
                "Humidity_Lower_percent": float(np.clip(hum + changes[i+N_HORIZONS] + low_delta[i+N_HORIZONS], 0, 100)),
                "Humidity_Upper_percent": float(np.clip(hum + changes[i+N_HORIZONS] + high_delta[i+N_HORIZONS], 0, 100)),
                "Model": model_name,
                "Validation_Score": self.report.get("validation_score_relative_to_persistence", {}).get(model_name, 1.0),
            })
        return pd.DataFrame(rows)

    def save_model(self, path):
        payload = {k: v for k, v in self.__dict__.items() if k not in {"frame", "dataset", "device"}}
        if "tcn" in self.models:
            # Save CPU copies so the model still loads if the GPU is unavailable.
            payload["tcn_state"] = {k: v.cpu() for k, v in self.models["tcn"].state_dict().items()}; payload["models"] = {k:v for k,v in self.models.items() if k != "tcn"}
        payload.update({"schema_version": SCHEMA_VERSION, "input_features": len(self.feature_names)})
        with open(path, "wb") as f: pickle.dump(payload, f)
        report_path = os.path.splitext(path)[0] + "_report.json"
        with open(report_path, "w", encoding="utf-8") as f: json.dump(self.report, f, indent=2)

    def load_model(self, path):
        with open(path, "rb") as f: payload = pickle.load(f)
        if payload.get("schema_version") != SCHEMA_VERSION or payload.get("feature_names") != self.feature_names:
            raise ValueError("Forecast model schema/features do not match current pipeline")
        for key, value in payload.items():
            if key not in {"schema_version", "input_features", "tcn_state"}: setattr(self, key, value)
        if "tcn_state" in payload:
            model = TemporalConvNet(payload["input_features"]).to(self.device)
            model.load_state_dict(payload["tcn_state"]); self.models["tcn"] = model

    @staticmethod
    def save_predictions_to_csv(predictions, output_file):
        predictions.to_csv(output_file, index=False)
