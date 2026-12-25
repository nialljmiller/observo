#!/usr/bin/env python3
"""Explainable, station-only storm outlook and diagnostic plots."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from daily_normal import DailyNormal
from daylight import evening_light
from plot_theme import COLORS, add_figure_header, apply_weather_plot_theme
from storm_alerts import TRACKED_CATEGORIES, refresh_official_alerts
from storm_model import update_daily_model

apply_weather_plot_theme()

# The normal dusk dominates the light component in the last two hours before
# sunset; it is not scored from then on. The measured ratio is still recorded.
EVENING_LIGHT_HOURS = 2.0

HISTORY_COLUMNS = [
    "Timestamp", "Score", "Level", "Pressure_Change_1h_hPa",
    "Pressure_Change_3h_hPa", "Humidity_Change_1h_percent",
    "Temperature_Change_1h_C", "Daylight_Lux_Ratio",
    "Pressure_Component", "Humidity_Component", "Temperature_Component",
    "Light_Component", "Convergence_Component",
]


def _nearest_value(frame: pd.DataFrame, column: str, target: pd.Timestamp):
    if column not in frame:
        return np.nan
    values = pd.to_numeric(frame[column], errors="coerce")
    valid = frame.loc[values.notna(), ["Timestamp"]].copy()
    if valid.empty:
        return np.nan
    valid["value"] = values[values.notna()].to_numpy()
    index = (valid["Timestamp"] - target).abs().idxmin()
    if abs(valid.loc[index, "Timestamp"] - target) > pd.Timedelta(minutes=20):
        return np.nan
    return float(valid.loc[index, "value"])


def _level(score: float) -> tuple[str, str]:
    if score >= 80:
        return "rapid_deterioration", "Rapid weather deterioration"
    if score >= 60:
        return "possible_storm", "Possible storm approach"
    if score >= 40:
        return "elevated", "Elevated storm indicators"
    if score >= 20:
        return "watch", "Atmospheric change detected"
    return "normal", "No strong local storm signal"


PRESSURE = "Secondary_Pressure_hPa_Smoothed"
HUMIDITY = "Ambient_Humidity_percent_Smoothed"
TEMPERATURE = "Ambient_Temperature_C_Smoothed"


def calculate_storm_outlook(data: pd.DataFrame, normal: DailyNormal | None = None) -> dict:
    """Score recent changes; this detects local evidence rather than radar weather.

    Each change is judged against the usual change at this time of day, because
    pressure dips every afternoon and humidity rises every evening. ``normal``
    holds the usual changes; by default it is made from ``data``. With too few
    earlier days a change is judged as it is.
    """
    frame = data.copy().sort_values("Timestamp")
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce", utc=True)
    frame = frame.dropna(subset=["Timestamp"])
    if frame.empty:
        raise ValueError("No timestamped observations for storm outlook")
    latest = frame["Timestamp"].iloc[-1]

    pressure_col, humidity_col, temperature_col = PRESSURE, HUMIDITY, TEMPERATURE
    normal = DailyNormal(frame, (PRESSURE, HUMIDITY, TEMPERATURE)) if normal is None else normal
    lux_col = "Camera_Lux_Recent_Smoothed"

    def change(column, delta):
        current = _nearest_value(frame, column, latest)
        previous = _nearest_value(frame, column, latest - delta)
        return current - previous if np.isfinite(current) and np.isfinite(previous) else np.nan

    pressure_1h = change(pressure_col, pd.Timedelta(hours=1))
    pressure_3h = change(pressure_col, pd.Timedelta(hours=3))
    humidity_1h = change(humidity_col, pd.Timedelta(hours=1))
    temperature_1h = change(temperature_col, pd.Timedelta(hours=1))
    current_lux = _nearest_value(frame, lux_col, latest)
    prior_lux = _nearest_value(frame, lux_col, latest - pd.Timedelta(minutes=30))
    daylight_ratio = np.nan
    if np.isfinite(current_lux) and np.isfinite(prior_lux) and prior_lux >= 500 and current_lux >= 50:
        daylight_ratio = max(0.0, min(1.0, current_lux / prior_lux))

    usual_p1 = normal.change(pressure_col, latest, pd.Timedelta(hours=1))
    usual_p3 = normal.change(pressure_col, latest, pd.Timedelta(hours=3))
    usual_rh = normal.change(humidity_col, latest, pd.Timedelta(hours=1))
    usual_t = normal.change(temperature_col, latest, pd.Timedelta(hours=1))

    def unusual(measured, usual):
        """The part of a change that is not usual at this hour; 0 when not measured."""
        if not np.isfinite(measured):
            return 0.0
        return measured - usual if np.isfinite(usual) else measured

    p1_drop = max(0.0, -unusual(pressure_1h, usual_p1))
    p3_drop = max(0.0, -unusual(pressure_3h, usual_p3))
    rh_rise = max(0.0, unusual(humidity_1h, usual_rh))
    temp_shift = abs(unusual(temperature_1h, usual_t))
    light_scored = np.isfinite(daylight_ratio) and not evening_light(latest, EVENING_LIGHT_HOURS)
    lux_drop = 1.0 - daylight_ratio if light_scored else 0.0

    pressure_component = min(35.0, 35.0 * p1_drop / 2.0) + min(15.0, 15.0 * p3_drop / 4.0)
    humidity_component = min(20.0, 20.0 * rh_rise / 15.0)
    temperature_component = min(10.0, 10.0 * temp_shift / 4.0)
    light_component = min(10.0, 10.0 * lux_drop / 0.75)
    convergence_component = 10.0 if p1_drop >= 1.0 and rh_rise >= 5.0 else 0.0
    score = min(100.0, pressure_component + humidity_component + temperature_component + light_component + convergence_component)
    level, headline = _level(score)

    evidence = []
    usual_text = lambda value, digits: f" (usual at this hour {value:+.{digits}f})" if np.isfinite(value) else ""
    if np.isfinite(pressure_1h):
        evidence.append(f"Pressure changed {pressure_1h:+.1f} hPa in 1 hour{usual_text(usual_p1, 1)}")
    if np.isfinite(humidity_1h):
        evidence.append(f"Humidity changed {humidity_1h:+.0f} percentage points in 1 hour{usual_text(usual_rh, 0)}")
    if np.isfinite(temperature_1h):
        evidence.append(f"Temperature changed {temperature_1h:+.1f} °C in 1 hour{usual_text(usual_t, 1)}")
    if light_scored and daylight_ratio < 0.7:
        evidence.append(f"Daylight camera lux fell {100 * (1 - daylight_ratio):.0f}% in 30 minutes")
    if not (np.isfinite(pressure_1h) or np.isfinite(pressure_3h)) and evidence:
        evidence.insert(0, "Pressure not available, so the score omits its main component")
    if not evidence:
        # Nothing could be compared: a score of 0 is not evidence of quiet weather.
        level, headline = "unknown", "Local storm signal not available"
        evidence.append("Insufficient recent change data; available channels remain monitored")

    return {
        "timestamp": latest.isoformat(),
        "score": round(score, 1),
        "level": level,
        "headline": headline,
        "horizon": "Local indicators for approximately the next 1–3 hours",
        "evidence": evidence,
        "limitations": "Experimental station-only outlook; it cannot see distant storms or guarantee that a storm will occur.",
        "metrics": {
            "pressure_change_1h_hpa": None if not np.isfinite(pressure_1h) else round(pressure_1h, 3),
            "pressure_change_3h_hpa": None if not np.isfinite(pressure_3h) else round(pressure_3h, 3),
            "humidity_change_1h_percent": None if not np.isfinite(humidity_1h) else round(humidity_1h, 3),
            "temperature_change_1h_c": None if not np.isfinite(temperature_1h) else round(temperature_1h, 3),
            "daylight_lux_ratio": None if not np.isfinite(daylight_ratio) else round(daylight_ratio, 4),
        },
        "components": {
            "pressure": round(pressure_component, 2),
            "humidity": round(humidity_component, 2),
            "temperature": round(temperature_component, 2),
            "light": round(light_component, 2),
            "convergence": round(convergence_component, 2),
        },
    }


def _atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _history_row(outlook: dict) -> dict:
    metrics, components = outlook["metrics"], outlook["components"]
    return {
        "Timestamp": outlook["timestamp"], "Score": outlook["score"], "Level": outlook["level"],
        "Pressure_Change_1h_hPa": metrics["pressure_change_1h_hpa"],
        "Pressure_Change_3h_hPa": metrics["pressure_change_3h_hpa"],
        "Humidity_Change_1h_percent": metrics["humidity_change_1h_percent"],
        "Temperature_Change_1h_C": metrics["temperature_change_1h_c"],
        "Daylight_Lux_Ratio": metrics["daylight_lux_ratio"],
        "Pressure_Component": components["pressure"], "Humidity_Component": components["humidity"],
        "Temperature_Component": components["temperature"], "Light_Component": components["light"],
        "Convergence_Component": components["convergence"],
    }


def _sync(path) -> None:
    """Force a finished file to disk before it replaces the good copy. Without
    this a power cut or disk fault can leave an empty file under the final name,
    and an empty history stops these products until someone repairs it."""
    descriptor = os.open(path, os.O_RDWR)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_history(history: pd.DataFrame, path: Path) -> pd.DataFrame:
    combined = history.reindex(columns=HISTORY_COLUMNS).copy()
    combined["Timestamp"] = pd.to_datetime(
        combined["Timestamp"], format="mixed", errors="coerce", utc=True,
    )
    combined = combined.dropna(subset=["Timestamp"])
    combined = combined.drop_duplicates("Timestamp", keep="last").sort_values("Timestamp")
    if not combined.empty:
        combined = combined[
            combined["Timestamp"] >= combined["Timestamp"].max() - pd.Timedelta(days=400)
        ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    combined.to_csv(temporary, index=False)
    _sync(temporary)
    os.replace(temporary, path)
    return combined


def update_history(outlook: dict, path: Path) -> pd.DataFrame:
    row = pd.DataFrame([_history_row(outlook)])
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=HISTORY_COLUMNS)
    combined = row if old.empty else pd.concat([old, row], ignore_index=True)
    return _write_history(combined, path)


def backfill_recent_history(data: pd.DataFrame, path: Path, lookback_days=7) -> pd.DataFrame:
    """Reconstruct derived history at 15-minute resolution from readings."""
    frame = data.copy().sort_values("Timestamp").reset_index(drop=True)
    frame["Timestamp"] = pd.to_datetime(
        frame["Timestamp"], format="mixed", errors="coerce", utc=True,
    )
    frame = frame.dropna(subset=["Timestamp"]).reset_index(drop=True)
    if frame.empty:
        return _write_history(pd.DataFrame(columns=HISTORY_COLUMNS), path)

    latest = frame["Timestamp"].iloc[-1]
    recent = (frame if lookback_days is None else
              frame[frame["Timestamp"] >= latest - pd.Timedelta(days=lookback_days)]).copy()
    recent["Bucket"] = recent["Timestamp"].dt.floor("15min")
    target_indices = recent.drop_duplicates("Bucket", keep="last").index.to_list()
    timestamps = frame["Timestamp"]
    normal = DailyNormal(frame, (PRESSURE, HUMIDITY, TEMPERATURE))
    rows = []
    for index in target_indices:
        target = timestamps.iloc[index]
        start = timestamps.searchsorted(target - pd.Timedelta(hours=3, minutes=25))
        try:
            rows.append(_history_row(calculate_storm_outlook(frame.iloc[start:index + 1], normal)))
        except ValueError:
            continue

    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=HISTORY_COLUMNS)
    old["Timestamp"] = pd.to_datetime(
        old.get("Timestamp"), format="mixed", errors="coerce", utc=True,
    )
    old = old[old["Timestamp"] < recent["Timestamp"].min()]
    recent_rows = pd.DataFrame(rows)
    combined = recent_rows if old.empty else pd.concat([old, recent_rows], ignore_index=True)
    return _write_history(combined, path)


def _alert_times(row):
    start = row.get("Onset")
    if pd.isna(start):
        start = row.get("Effective")
    if pd.isna(start):
        start = row.get("Sent")
    end = row.get("Ends")
    if pd.isna(end):
        end = row.get("Expires")
    return start, end


def _shade_official_alerts(axes, alerts: pd.DataFrame, window_start, window_end) -> None:
    if alerts is None or alerts.empty:
        return
    alerts = alerts[alerts["Category"].isin(TRACKED_CATEGORIES)]
    colors = {
        "tornado_warning": "#b2182b", "tornado_watch": "#d6604d",
        "severe_thunderstorm_warning": "#d99a00", "severe_thunderstorm_watch": "#f2cf5b",
        "special_weather_statement": "#777777",
    }
    labelled = set()
    for _, alert in alerts.iterrows():
        start, end = _alert_times(alert)
        if pd.isna(start) or pd.isna(end) or end < window_start or start > window_end:
            continue
        category = alert.get("Category")
        label = str(alert.get("Event")) if category not in labelled else None
        labelled.add(category)
        for axis in axes:
            axis.axvspan(start, end, color=colors.get(category, "#777777"), alpha=.16,
                        linewidth=.8, label=label if axis is axes[0] else None)


def plot_history(history: pd.DataFrame, destination: Path, span: pd.Timedelta, title: str, local_tz, alerts=None) -> None:
    latest = history["Timestamp"].max()
    frame = history[history["Timestamp"] >= latest - span].copy().sort_values("Timestamp")
    # Matplotlib joins adjacent rows even when the station was offline. Insert
    # explicit NaN separators so an outage is displayed as a gap, not a
    # fictional gradual trend between two distant observations.
    gap_rows = []
    gaps = frame["Timestamp"].diff() > pd.Timedelta(minutes=30)
    for index in frame.index[gaps]:
        previous_position = frame.index.get_loc(index) - 1
        row = {column: np.nan for column in frame.columns}
        row["Timestamp"] = frame.iloc[previous_position]["Timestamp"] + pd.Timedelta(seconds=1)
        gap_rows.append(row)
    if gap_rows:
        frame = pd.concat([frame, pd.DataFrame(gap_rows)], ignore_index=True).sort_values("Timestamp")
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    _shade_official_alerts(axes, alerts, latest - span, latest)
    marker = "o" if len(frame) <= 120 else None

    for low, high, color in (
        (0, 20, "#dcefd0"), (20, 40, "#f5f2c6"),
        (40, 60, "#f3dfb3"), (60, 80, "#efc3a8"), (80, 100, "#f2c5bd"),
    ):
        axes[0].axhspan(low, high, color=color, alpha=0.72, linewidth=0)
    axes[0].plot(
        frame.Timestamp, frame.Score, color=COLORS["red"], linewidth=2.2,
        marker=marker, markersize=3.5, label="Storm evidence score",
    )
    for threshold in (20, 40, 60, 80):
        axes[0].axhline(threshold, color=COLORS["muted"], linestyle="--", linewidth=0.7)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("score / 100")
    axes[0].set_title("Combined Local Evidence")
    axes[0].legend(loc="upper left")

    component_columns = [
        "Pressure_Component", "Humidity_Component", "Temperature_Component",
        "Light_Component", "Convergence_Component",
    ]
    component_values = [
        pd.to_numeric(frame[column], errors="coerce")
        for column in component_columns
    ]
    axes[1].stackplot(
        frame.Timestamp, *component_values,
        labels=["Pressure", "Humidity", "Temperature", "Light", "Convergence"],
        colors=[COLORS["teal"], COLORS["green"], COLORS["red"], COLORS["amber"], COLORS["violet"]],
        alpha=0.82,
    )
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("points")
    axes[1].set_title("Score Contributions")
    axes[1].legend(ncol=5, loc="upper left")

    axes[2].plot(frame.Timestamp, frame.Pressure_Change_1h_hPa, label="1-hour change", color=COLORS["teal"])
    axes[2].plot(frame.Timestamp, frame.Pressure_Change_3h_hPa, label="3-hour change", color=COLORS["violet"])
    axes[2].axhline(0, color=COLORS["muted"], linewidth=.8)
    axes[2].set_ylabel("hPa")
    axes[2].set_title("Pressure Tendency")
    axes[2].legend(loc="upper left")

    humidity_ax = axes[3]
    temperature_ax = humidity_ax.twinx()
    humidity_ax.plot(frame.Timestamp, frame.Humidity_Change_1h_percent, label="Humidity", color=COLORS["green"])
    temperature_ax.plot(frame.Timestamp, frame.Temperature_Change_1h_C, label="Temperature", color=COLORS["red"])
    humidity_ax.axhline(0, color=COLORS["muted"], linewidth=.8)
    humidity_ax.set_ylabel("humidity change (% points)", color=COLORS["green"])
    temperature_ax.set_ylabel("temperature change (°C)", color=COLORS["red"])
    humidity_ax.set_title("One-Hour Humidity and Temperature Change")
    humidity_ax.legend(loc="upper left")
    temperature_ax.legend(loc="upper right")
    humidity_ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M", tz=local_tz))
    humidity_ax.set_xlim(latest - span, latest + span * 0.015)
    humidity_ax.tick_params(axis="x", rotation=30)
    add_figure_header(fig, title.upper())
    fig.tight_layout(rect=(0, 0, 1, .945), pad=.7)
    temporary = destination.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=120); plt.close(fig); os.replace(temporary, destination)


def generate_storm_warning_products(data, base_dir, local_tz) -> dict:
    base = Path(base_dir)
    outlook = calculate_storm_outlook(data)
    alerts, official = refresh_official_alerts(base)
    outlook["official_alerts"] = official
    history_path = base / "storm_warning_history.csv"
    existing = pd.read_csv(history_path) if history_path.exists() else pd.DataFrame()
    existing_timestamps = pd.to_datetime(
        existing.get("Timestamp"), format="mixed", errors="coerce", utc=True,
    )
    latest_history = existing_timestamps.max() if not existing_timestamps.empty else pd.NaT
    outlook_time = pd.Timestamp(outlook["timestamp"])
    if pd.isna(latest_history) or outlook_time - latest_history > pd.Timedelta(minutes=30):
        history = backfill_recent_history(data, history_path)
    else:
        history = update_history(outlook, history_path)
    outlook["learned_model"] = update_daily_model(history, alerts, outlook, base, local_tz=local_tz)
    _atomic_json(outlook, base / "storm_warning.json")
    plot_history(history, base / "storm_warning_24h.png", pd.Timedelta(hours=24), "Local Storm Outlook | Last 24 Hours", local_tz, alerts)
    plot_history(history, base / "storm_warning_7d.png", pd.Timedelta(days=7), "Local Storm Outlook | Last 7 Days", local_tz, alerts)
    return outlook
