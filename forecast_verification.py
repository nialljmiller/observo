#!/usr/bin/env python3
"""Point-in-time forecast archiving, delayed verification, and skill reporting."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_theme import COLORS, MODEL_COLORS, add_figure_header, apply_weather_plot_theme
from weather_schema import repair_combined_sensor_values

apply_weather_plot_theme()

ARCHIVE_COLUMNS = [
    "Issued_At", "Timestamp", "Horizon_Minutes", "Model", "Pipeline_Version",
    "Model_Training_End", "Validation_Score", "Predicted_Temperature_C",
    "Temperature_Lower_C", "Temperature_Upper_C", "Predicted_Humidity_percent",
    "Humidity_Lower_percent", "Humidity_Upper_percent",
]

VERIFICATION_COLUMNS = ARCHIVE_COLUMNS + [
    "Observed_At", "Actual_Temperature_C", "Actual_Humidity_percent",
    "Temperature_Error_C", "Temperature_Absolute_Error_C",
    "Temperature_Squared_Error_C2", "Humidity_Error_percent",
    "Humidity_Absolute_Error_percent", "Humidity_Squared_Error_percent2",
    "Temperature_Interval_Hit", "Humidity_Interval_Hit", "Verified_At",
]

def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _atomic_json(value, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp, path)


def archive_candidate_forecasts(
    candidates: list[pd.DataFrame], archive_path, *, training_end=None,
    pipeline_version=4,
) -> int:
    """Append candidate forecasts, idempotently keyed by issue/target/model."""
    path = Path(archive_path)
    incoming = pd.concat(candidates, ignore_index=True) if candidates else pd.DataFrame()
    if incoming.empty:
        return 0
    incoming = incoming.copy()
    incoming["Pipeline_Version"] = pipeline_version
    incoming["Model_Training_End"] = training_end
    incoming = incoming.reindex(columns=ARCHIVE_COLUMNS)
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=ARCHIVE_COLUMNS)
    for frame in (incoming, existing):
        for column in ("Issued_At", "Timestamp"):
            frame[column] = pd.to_datetime(frame[column], errors="coerce", utc=True).dt.strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ"
            )
    combined = incoming.copy() if existing.empty else pd.concat([existing, incoming], ignore_index=True)
    keys = ["Issued_At", "Timestamp", "Model"]
    before = len(existing)
    combined = combined.drop_duplicates(keys, keep="last").sort_values(keys)
    _atomic_csv(combined[ARCHIVE_COLUMNS], path)
    return max(0, len(combined) - before)


def verify_matured_forecasts(archive_path, weather_data, verification_path) -> int:
    """Match passed target times to the closest raw observation within 3 minutes."""
    archive_path, verification_path = Path(archive_path), Path(verification_path)
    if not archive_path.exists():
        return 0
    archive = pd.read_csv(archive_path)
    if archive.empty:
        return 0
    for column in ("Issued_At", "Timestamp"):
        archive[column] = pd.to_datetime(archive[column], errors="coerce", utc=True)
    weather = pd.read_csv(weather_data) if isinstance(weather_data, (str, os.PathLike)) else weather_data.copy()
    weather = repair_combined_sensor_values(weather)
    weather["Timestamp"] = pd.to_datetime(weather["Timestamp"], errors="coerce", utc=True)
    weather["Combined_Temperature_C"] = pd.to_numeric(weather["Combined_Temperature_C"], errors="coerce")
    weather["Combined_Humidity_percent"] = pd.to_numeric(weather["Combined_Humidity_percent"], errors="coerce")
    weather = weather.dropna(subset=["Timestamp", "Combined_Temperature_C", "Combined_Humidity_percent"]).sort_values("Timestamp")
    matured = archive[archive["Timestamp"] <= weather["Timestamp"].max()].copy()
    if matured.empty:
        return 0
    observed = weather[["Timestamp", "Combined_Temperature_C", "Combined_Humidity_percent"]].rename(columns={
        "Timestamp": "Observed_At", "Combined_Temperature_C": "Actual_Temperature_C",
        "Combined_Humidity_percent": "Actual_Humidity_percent",
    })
    matched = pd.merge_asof(
        matured.sort_values("Timestamp"), observed, left_on="Timestamp",
        right_on="Observed_At", direction="nearest", tolerance=pd.Timedelta(minutes=3),
    ).dropna(subset=["Observed_At"])
    if matched.empty:
        return 0
    numeric = [
        "Predicted_Temperature_C", "Temperature_Lower_C", "Temperature_Upper_C",
        "Predicted_Humidity_percent", "Humidity_Lower_percent", "Humidity_Upper_percent",
    ]
    for column in numeric:
        matched[column] = pd.to_numeric(matched[column], errors="coerce")
    matched["Temperature_Error_C"] = matched["Predicted_Temperature_C"] - matched["Actual_Temperature_C"]
    matched["Temperature_Absolute_Error_C"] = matched["Temperature_Error_C"].abs()
    matched["Temperature_Squared_Error_C2"] = matched["Temperature_Error_C"] ** 2
    matched["Humidity_Error_percent"] = matched["Predicted_Humidity_percent"] - matched["Actual_Humidity_percent"]
    matched["Humidity_Absolute_Error_percent"] = matched["Humidity_Error_percent"].abs()
    matched["Humidity_Squared_Error_percent2"] = matched["Humidity_Error_percent"] ** 2
    matched["Temperature_Interval_Hit"] = (
        (matched["Actual_Temperature_C"] >= matched["Temperature_Lower_C"])
        & (matched["Actual_Temperature_C"] <= matched["Temperature_Upper_C"])
    ).astype(int)
    matched["Humidity_Interval_Hit"] = (
        (matched["Actual_Humidity_percent"] >= matched["Humidity_Lower_percent"])
        & (matched["Actual_Humidity_percent"] <= matched["Humidity_Upper_percent"])
    ).astype(int)
    matched["Verified_At"] = weather["Timestamp"].max()
    previous = pd.read_csv(verification_path) if verification_path.exists() else pd.DataFrame(columns=VERIFICATION_COLUMNS)
    new_verified = matched.reindex(columns=VERIFICATION_COLUMNS)
    for frame in (previous, new_verified):
        for column in ("Issued_At", "Timestamp", "Observed_At", "Verified_At"):
            frame[column] = pd.to_datetime(frame[column], errors="coerce", utc=True).dt.strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ"
            )
    combined = new_verified.copy() if previous.empty else pd.concat(
        [previous, new_verified], ignore_index=True
    )
    keys = ["Issued_At", "Timestamp", "Model"]
    before = len(previous)
    combined = combined.drop_duplicates(keys, keep="last").sort_values(keys)
    _atomic_csv(combined[VERIFICATION_COLUMNS], verification_path)
    return max(0, len(combined) - before)


def _scope_metrics(frame: pd.DataFrame) -> dict:
    output = {"models": {}, "bias_correction_candidates": {}}
    if frame.empty:
        return output
    persistence = frame[frame["Model"] == "persistence"].set_index(["Issued_At", "Timestamp"])
    for model, group in frame.groupby("Model"):
        horizons = {}
        for horizon, part in group.groupby("Horizon_Minutes"):
            horizons[str(int(horizon))] = {
                "count": int(len(part)),
                "temperature_mae_c": float(part["Temperature_Absolute_Error_C"].mean()),
                "temperature_rmse_c": float(np.sqrt(part["Temperature_Squared_Error_C2"].mean())),
                "temperature_bias_c": float(part["Temperature_Error_C"].mean()),
                "temperature_interval_coverage": float(part["Temperature_Interval_Hit"].mean()),
                "humidity_mae_percent": float(part["Humidity_Absolute_Error_percent"].mean()),
                "humidity_rmse_percent": float(np.sqrt(part["Humidity_Squared_Error_percent2"].mean())),
                "humidity_bias_percent": float(part["Humidity_Error_percent"].mean()),
                "humidity_interval_coverage": float(part["Humidity_Interval_Hit"].mean()),
            }
        paired = group.set_index(["Issued_At", "Timestamp"]).join(
            persistence[["Temperature_Absolute_Error_C", "Humidity_Absolute_Error_percent"]],
            rsuffix="_persistence", how="inner",
        )
        temp_skill = float(paired["Temperature_Absolute_Error_C"].mean() / paired["Temperature_Absolute_Error_C_persistence"].mean()) if len(paired) and paired["Temperature_Absolute_Error_C_persistence"].mean() > 0 else None
        humidity_skill = float(paired["Humidity_Absolute_Error_percent"].mean() / paired["Humidity_Absolute_Error_percent_persistence"].mean()) if len(paired) and paired["Humidity_Absolute_Error_percent_persistence"].mean() > 0 else None
        output["models"][model] = {"count": int(len(group)), "temperature_skill_vs_persistence": temp_skill, "humidity_skill_vs_persistence": humidity_skill, "horizons": horizons}
        recent = group[group["Horizon_Minutes"].isin([60, 180, 300])]
        output["bias_correction_candidates"][model] = {
            str(int(h)): {"temperature_c": float(p["Temperature_Error_C"].mean()), "humidity_percent": float(p["Humidity_Error_percent"].mean()), "count": int(len(p))}
            for h, p in recent.groupby("Horizon_Minutes")
        }
    return output


def generate_verification_products(
    verification_path, metrics_path, skill_plot, scatter_plot,
    leaderboard_plot=None, coverage_plot=None,
) -> dict:
    def placeholders(message):
        for destination, title in (
            (skill_plot, "Live Forecast Skill"),
            (scatter_plot, "Predicted Versus Observed"),
            (leaderboard_plot, "Model Leaderboard Over Time"),
            (coverage_plot, "Forecast Interval Calibration"),
        ):
            if destination is None:
                continue
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title); ax.set_axis_off(); fig.tight_layout()
            tmp = f"{destination}.tmp.png"; fig.savefig(tmp, dpi=120); plt.close(fig); os.replace(tmp, destination)

    path = Path(verification_path)
    if not path.exists():
        metrics = {"status": "collecting", "verified_forecasts": 0, "scopes": {}}
        _atomic_json(metrics, Path(metrics_path)); placeholders("Collecting the first completed forecasts…"); return metrics
    frame = pd.read_csv(path)
    if frame.empty:
        metrics = {"status": "collecting", "verified_forecasts": 0, "scopes": {}}
        _atomic_json(metrics, Path(metrics_path)); placeholders("Collecting the first completed forecasts…"); return metrics
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce", utc=True)
    for column in VERIFICATION_COLUMNS:
        if column not in {"Issued_At", "Timestamp", "Observed_At", "Verified_At", "Model", "Model_Training_End"}:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    latest = frame["Timestamp"].max()
    scopes = {}
    for label, delta in (("24_hours", "24h"), ("7_days", "7d"), ("30_days", "30d"), ("all", None)):
        subset = frame if delta is None else frame[frame["Timestamp"] >= latest - pd.Timedelta(delta)]
        scopes[label] = _scope_metrics(subset)
    metrics = {"status": "active", "generated_at": pd.Timestamp.now(tz="UTC").isoformat(), "verified_forecasts": int(len(frame)), "first_target": frame["Timestamp"].min().isoformat(), "latest_target": latest.isoformat(), "scopes": scopes}
    _atomic_json(metrics, Path(metrics_path))

    recent = frame[frame["Timestamp"] >= latest - pd.Timedelta(days=7)]
    focus = recent[recent["Horizon_Minutes"].isin([10, 60, 180, 300])]
    fig, axs = plt.subplots(2, 2, figsize=(14, 9))
    for model, group in focus.groupby("Model"):
        agg = group.groupby("Horizon_Minutes").agg(temp_mae=("Temperature_Absolute_Error_C", "mean"), temp_bias=("Temperature_Error_C", "mean"), hum_mae=("Humidity_Absolute_Error_percent", "mean"), hum_bias=("Humidity_Error_percent", "mean")).reset_index()
        x = agg["Horizon_Minutes"] / 60
        color = MODEL_COLORS.get(model, COLORS["muted"])
        axs[0,0].plot(x, agg.temp_mae, marker="o", label=model, color=color); axs[0,1].plot(x, agg.temp_bias, marker="o", label=model, color=color)
        axs[1,0].plot(x, agg.hum_mae, marker="o", label=model, color=color); axs[1,1].plot(x, agg.hum_bias, marker="o", label=model, color=color)
    for ax, title, ylabel in zip(axs.flat, ["Temperature MAE", "Temperature Bias", "Humidity MAE", "Humidity Bias"], ["°C", "°C", "% RH", "% RH"]):
        ax.set_title(title); ax.set_xlabel("Forecast horizon (hours)"); ax.set_ylabel(ylabel); ax.grid(alpha=.55); ax.axhline(0, color=COLORS["muted"], lw=.7); ax.legend(fontsize=8)
    add_figure_header(fig, "LIVE FORECAST VERIFICATION  |  LAST 7 DAYS"); fig.tight_layout(rect=(0,0,1,.945), pad=.7); tmp=f"{skill_plot}.tmp.png"; fig.savefig(tmp,dpi=120); plt.close(fig); os.replace(tmp,skill_plot)

    chosen = recent[recent["Model"] != "persistence"]
    fig, (ta, ha) = plt.subplots(1, 2, figsize=(13, 5))
    for model, group in chosen.groupby("Model"):
        color = MODEL_COLORS.get(model, COLORS["muted"])
        ta.scatter(group.Actual_Temperature_C, group.Predicted_Temperature_C, s=10, alpha=.35, label=model, color=color)
        ha.scatter(group.Actual_Humidity_percent, group.Predicted_Humidity_percent, s=10, alpha=.35, label=model, color=color)
    for ax, label in ((ta, "Temperature (°C)"), (ha, "Humidity (% RH)")):
        limits=ax.get_xlim(); low=min(limits[0],ax.get_ylim()[0]); high=max(limits[1],ax.get_ylim()[1]); ax.plot([low,high],[low,high],linestyle="--",color=COLORS["white"],lw=1,label="Perfect"); ax.set_xlabel(f"Actual {label}"); ax.set_ylabel(f"Predicted {label}"); ax.grid(alpha=.55); ax.legend(fontsize=8)
    add_figure_header(fig, "PREDICTED VERSUS OBSERVED  |  LAST 7 DAYS"); fig.tight_layout(rect=(0,0,1,.945), pad=.7); tmp=f"{scatter_plot}.tmp.png"; fig.savefig(tmp,dpi=120); plt.close(fig); os.replace(tmp,scatter_plot)

    if leaderboard_plot:
        leaderboard = frame.copy()
        leaderboard["period"] = leaderboard["Timestamp"].dt.floor("6h")
        persistence_rows = leaderboard[leaderboard["Model"] == "persistence"][[
            "Issued_At", "Timestamp", "Temperature_Absolute_Error_C",
            "Humidity_Absolute_Error_percent",
        ]].rename(columns={
            "Temperature_Absolute_Error_C": "persistence_temp_error",
            "Humidity_Absolute_Error_percent": "persistence_humidity_error",
        })
        paired = leaderboard.merge(
            persistence_rows, on=["Issued_At", "Timestamp"], how="inner"
        )
        fig, ax = plt.subplots(figsize=(13, 6))
        for model, group in paired.groupby("Model"):
            points = []
            for period, part in group.groupby("period"):
                temp_base = part["persistence_temp_error"].mean()
                humidity_base = part["persistence_humidity_error"].mean()
                if temp_base > 0 and humidity_base > 0:
                    score = 0.5 * (
                        part["Temperature_Absolute_Error_C"].mean() / temp_base
                        + part["Humidity_Absolute_Error_percent"].mean() / humidity_base
                    )
                    points.append((period, score))
            if points:
                x, y = zip(*points)
                ax.plot(x, y, marker="o", label=model, color=MODEL_COLORS.get(model, COLORS["muted"]))
        ax.axhline(1.0, color=COLORS["white"], linestyle="--", linewidth=1, label="Persistence level")
        ax.set_ylabel("Combined error relative to persistence")
        ax.set_xlabel("Target time (six-hour windows)")
        add_figure_header(fig, "LIVE MODEL LEADERBOARD OVER TIME  |  LOWER IS BETTER")
        ax.grid(alpha=.3); ax.legend(ncol=2); fig.autofmt_xdate(); fig.tight_layout(rect=(0,0,1,.945), pad=.7)
        tmp=f"{leaderboard_plot}.tmp.png"; fig.savefig(tmp,dpi=120); plt.close(fig); os.replace(tmp,leaderboard_plot)

    if coverage_plot:
        fig, (ta, ha) = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        for model, group in recent.groupby("Model"):
            coverage = group.groupby("Horizon_Minutes").agg(
                temperature=("Temperature_Interval_Hit", "mean"),
                humidity=("Humidity_Interval_Hit", "mean"),
            ).reset_index()
            x = coverage["Horizon_Minutes"] / 60.0
            color = MODEL_COLORS.get(model, COLORS["muted"])
            ta.plot(x, coverage["temperature"], label=model, color=color)
            ha.plot(x, coverage["humidity"], label=model, color=color)
        for ax, title in ((ta, "Temperature"), (ha, "Relative Humidity")):
            ax.axhline(.8, color=COLORS["white"], linestyle="--", linewidth=1, label="Nominal 80%")
            ax.set_title(title); ax.set_xlabel("Forecast horizon (hours)")
            ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=8)
        ta.set_ylabel("Observed interval coverage")
        add_figure_header(fig, "80% FORECAST INTERVAL CALIBRATION  |  LAST 7 DAYS")
        fig.tight_layout(rect=(0,0,1,.945), pad=.7); tmp=f"{coverage_plot}.tmp.png"; fig.savefig(tmp,dpi=120); plt.close(fig); os.replace(tmp,coverage_plot)
    return metrics
