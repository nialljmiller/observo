#!/usr/bin/env python3
"""Independent local rain-evidence stream from station measurements."""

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

from daylight import evening_light
from plot_theme import COLORS, add_figure_header, apply_weather_plot_theme

apply_weather_plot_theme()

# The light is compared with three hours earlier, so the normal dusk affects the
# score from about three hours before sunset; it is not scored from then on.
EVENING_LIGHT_HOURS = 3.0

HISTORY_COLUMNS = [
    "Timestamp", "Score", "Approach_Score", "Score_Change_1h", "Level", "Humidity_percent", "Humidity_Change_1h_percent",
    "Temperature_Change_1h_C", "Temperature_Change_3h_C", "Light_3h_Ratio",
    "Humidity_Level_Component", "Humidity_Rise_Component", "Cooling_Component",
    "Light_Component", "Convergence_Component",
]


def _nearest(frame, column, target):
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


def calculate_rain_evidence(data: pd.DataFrame) -> dict:
    frame = data.copy().sort_values("Timestamp")
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce", utc=True)
    frame = frame.dropna(subset=["Timestamp"])
    if frame.empty:
        raise ValueError("No timestamped observations for rain evidence")
    latest = frame["Timestamp"].iloc[-1]
    humidity_col = "Ambient_Humidity_percent_Smoothed"
    temperature_col = "Ambient_Temperature_C_Smoothed"
    light_col = "Camera_Lux_Recent_Smoothed"

    humidity = _nearest(frame, humidity_col, latest)
    h1 = _nearest(frame, humidity_col, latest - pd.Timedelta(hours=1))
    t0 = _nearest(frame, temperature_col, latest)
    t1 = _nearest(frame, temperature_col, latest - pd.Timedelta(hours=1))
    t3 = _nearest(frame, temperature_col, latest - pd.Timedelta(hours=3))
    lux = _nearest(frame, light_col, latest)
    lux3 = _nearest(frame, light_col, latest - pd.Timedelta(hours=3))
    humidity_change = humidity - h1 if np.isfinite(humidity) and np.isfinite(h1) else np.nan
    temp_1h = t0 - t1 if np.isfinite(t0) and np.isfinite(t1) else np.nan
    temp_3h = t0 - t3 if np.isfinite(t0) and np.isfinite(t3) else np.nan
    light_ratio = lux / lux3 if np.isfinite(lux) and np.isfinite(lux3) and lux3 >= 500 and lux >= 50 else np.nan

    light_scored = np.isfinite(light_ratio) and not evening_light(latest, EVENING_LIGHT_HOURS)

    humidity_level = min(25.0, max(0.0, (humidity - 65.0) * 25.0 / 25.0)) if np.isfinite(humidity) else 0.0
    humidity_rise = min(25.0, max(0.0, humidity_change) * 25.0 / 8.0) if np.isfinite(humidity_change) else 0.0
    cooling = min(20.0, max(0.0, -temp_1h) * 20.0 / 2.0) if np.isfinite(temp_1h) else 0.0
    light_drop = min(15.0, max(0.0, 1.0 - light_ratio) * 15.0 / .7) if light_scored else 0.0
    convergence = 15.0 if humidity_change >= 3.0 and temp_1h <= -.5 else 0.0
    score = min(100.0, humidity_level + humidity_rise + cooling + light_drop + convergence)
    if score >= 70:
        level, headline = "likely", "Rain signature detected"
    elif score >= 45:
        level, headline = "possible", "Possible rain signature"
    elif score >= 25:
        level, headline = "damp", "Humid or changing conditions"
    else:
        level, headline = "dry", "No strong local rain signal"
    if not np.isfinite(humidity):
        # Humidity carries most of the score; without it a low score says nothing.
        level, headline = "unknown", "Rain signal not available: no humidity reading"
    evidence = []
    if np.isfinite(humidity): evidence.append(f"Humidity {humidity:.0f}%")
    if np.isfinite(humidity_change): evidence.append(f"1-hour humidity change {humidity_change:+.1f} points")
    if np.isfinite(temp_1h): evidence.append(f"1-hour temperature change {temp_1h:+.1f} °C")
    if light_scored: evidence.append(f"Light {100 * light_ratio:.0f}% of three hours earlier")
    return {
        "timestamp": latest.isoformat(), "score": round(score, 1), "level": level,
        "headline": headline, "evidence": evidence,
        "metrics": {
            "humidity_percent": None if not np.isfinite(humidity) else humidity,
            "humidity_change_1h_percent": None if not np.isfinite(humidity_change) else humidity_change,
            "temperature_change_1h_c": None if not np.isfinite(temp_1h) else temp_1h,
            "temperature_change_3h_c": None if not np.isfinite(temp_3h) else temp_3h,
            "light_3h_ratio": None if not np.isfinite(light_ratio) else light_ratio,
        },
        "components": {"humidity_level": humidity_level, "humidity_rise": humidity_rise,
                       "cooling": cooling, "light": light_drop, "convergence": convergence},
    }


def calculate_rain_stream(data: pd.DataFrame) -> dict:
    """Add a developing-rain signal based on the one-hour score acceleration."""
    current = calculate_rain_evidence(data)
    latest = pd.Timestamp(current["timestamp"])
    frame = data.copy()
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce", utc=True)
    earlier = frame[frame["Timestamp"] <= latest - pd.Timedelta(hours=1)]
    prior_score = calculate_rain_evidence(earlier)["score"] if not earlier.empty else np.nan
    change = current["score"] - prior_score if np.isfinite(prior_score) else np.nan
    approach = min(100.0, .8 * current["score"] + .8 * max(0.0, change)) if np.isfinite(change) else .8 * current["score"]
    current["approach_score"] = round(approach, 1)
    current["score_change_1h"] = None if not np.isfinite(change) else round(change, 1)
    if approach >= 70 and current["score"] >= 30:
        current["approach_level"] = "developing"
        current["approach_headline"] = "Rain may be developing or beginning"
    elif approach >= 45 and current["score"] >= 25:
        current["approach_level"] = "watch"
        current["approach_headline"] = "Rain-like conditions are increasing"
    else:
        current["approach_level"] = "quiet"
        current["approach_headline"] = "No strong developing-rain signal"
    if current["level"] == "unknown":
        current["approach_level"] = "unknown"
        current["approach_headline"] = "Developing-rain signal not available"
    return current


def _row(value):
    m, c = value["metrics"], value["components"]
    return {"Timestamp": value["timestamp"], "Score": value["score"], "Level": value["level"],
            "Approach_Score": value.get("approach_score"), "Score_Change_1h": value.get("score_change_1h"),
            "Humidity_percent": m["humidity_percent"], "Humidity_Change_1h_percent": m["humidity_change_1h_percent"],
            "Temperature_Change_1h_C": m["temperature_change_1h_c"], "Temperature_Change_3h_C": m["temperature_change_3h_c"],
            "Light_3h_Ratio": m["light_3h_ratio"], "Humidity_Level_Component": c["humidity_level"],
            "Humidity_Rise_Component": c["humidity_rise"], "Cooling_Component": c["cooling"],
            "Light_Component": c["light"], "Convergence_Component": c["convergence"]}


def _write_json(value, path):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _sync(path) -> None:
    """Force a finished file to disk before it replaces the good copy. Without
    this a power cut or disk fault can leave an empty file under the final name,
    and an empty history stops these products until someone repairs it."""
    descriptor = os.open(path, os.O_RDWR)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _update_history(data, current, path):
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=HISTORY_COLUMNS)
    # The CSV holds "YYYY-MM-DD HH:MM:SS+00:00", new rows ISO "T" timestamps. Without
    # format="mixed" pandas applies the first row's format to all rows and turns
    # every new row into NaT, which dropped it (no row was added after 2026-10-05).
    latest = pd.to_datetime(old["Timestamp"], format="mixed", errors="coerce", utc=True).max() if not old.empty else pd.NaT
    rows = []
    frame = data.sort_values("Timestamp").reset_index(drop=True)
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce", utc=True)
    if pd.isna(latest) or frame.Timestamp.max() - latest > pd.Timedelta(minutes=30):
        # Empty history, or a gap: reconstruct up to 7 days, only after the last row.
        recent = frame[frame.Timestamp >= frame.Timestamp.max() - pd.Timedelta(days=7)]
        if pd.notna(latest):
            recent = recent[recent.Timestamp > latest]
        targets = recent.assign(Bucket=recent.Timestamp.dt.floor("15min")).drop_duplicates("Bucket", keep="last").index
        for index in targets:
            start = frame.Timestamp.searchsorted(frame.loc[index, "Timestamp"] - pd.Timedelta(hours=3, minutes=20))
            rows.append(_row(calculate_rain_stream(frame.iloc[start:index + 1])))
    else:
        rows.append(_row(current))
    incoming = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
    combined = incoming if old.empty else pd.concat(
        [old.dropna(axis=1, how="all"), incoming.dropna(axis=1, how="all")], ignore_index=True,
    )
    combined = combined.reindex(columns=HISTORY_COLUMNS)
    combined["Timestamp"] = pd.to_datetime(combined.Timestamp, format="mixed", errors="coerce", utc=True)
    combined = combined.dropna(subset=["Timestamp"]).drop_duplicates("Timestamp", keep="last").sort_values("Timestamp")
    combined = combined[combined.Timestamp >= combined.Timestamp.max() - pd.Timedelta(days=400)]
    temporary = path.with_suffix(".csv.tmp")
    combined.to_csv(temporary, index=False)
    _sync(temporary)
    os.replace(temporary, path)
    return combined


def _plot(history, destination, span, title, local_tz, confirmations=None):
    latest = history.Timestamp.max()
    frame = history[history.Timestamp >= latest - span].copy()
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.5), sharex=True)
    axes[0].plot(frame.Timestamp, frame.Score, color=COLORS["teal"], linewidth=2, label="Rain evidence")
    axes[0].plot(frame.Timestamp, frame.Approach_Score, color=COLORS["violet"], linewidth=1.7,
                 linestyle="--", label="Developing rain")
    if confirmations is not None and not confirmations.empty:
        observed = confirmations[confirmations["Raining"].astype(str).str.lower().isin({"true", "1"})].copy()
        observed["Timestamp"] = pd.to_datetime(observed.Timestamp, errors="coerce", utc=True)
        observed = observed[(observed.Timestamp >= latest - span) & (observed.Timestamp <= latest)]
        for index, timestamp in enumerate(observed.Timestamp.dropna()):
            nearest = (frame.Timestamp - timestamp).abs().idxmin()
            axes[0].scatter(timestamp, frame.loc[nearest, "Score"], marker="*", s=130,
                            color=COLORS["amber"], edgecolor=COLORS["red"], zorder=5,
                            label="Confirmed rain" if index == 0 else None)
    axes[0].axhline(45, color=COLORS["amber"], linestyle="--", linewidth=.8)
    axes[0].axhline(70, color=COLORS["red"], linestyle="--", linewidth=.8)
    axes[0].set_ylim(0, 100); axes[0].set_ylabel("score / 100"); axes[0].set_title("Independent Rain Evidence")
    axes[0].legend(loc="upper left")
    components = ["Humidity_Level_Component", "Humidity_Rise_Component", "Cooling_Component", "Light_Component", "Convergence_Component"]
    axes[1].stackplot(frame.Timestamp, *[pd.to_numeric(frame[c], errors="coerce") for c in components],
                      labels=["Humidity level", "Humidity rise", "Cooling", "Light", "Convergence"],
                      colors=[COLORS["green"], COLORS["teal"], COLORS["violet"], COLORS["amber"], COLORS["red"]], alpha=.82)
    axes[1].set_ylabel("points"); axes[1].set_title("Rain Score Contributions"); axes[1].legend(ncol=5, loc="upper left")
    twin = axes[2].twinx()
    axes[2].plot(frame.Timestamp, frame.Humidity_Change_1h_percent, color=COLORS["green"], label="Humidity")
    twin.plot(frame.Timestamp, frame.Temperature_Change_1h_C, color=COLORS["red"], label="Temperature")
    axes[2].axhline(0, color=COLORS["muted"], linewidth=.8)
    axes[2].set_ylabel("humidity change"); twin.set_ylabel("temperature change (°C)")
    axes[2].set_title("One-Hour Humidity and Temperature Change")
    axes[2].legend(loc="upper left"); twin.legend(loc="upper right")
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M", tz=local_tz))
    add_figure_header(fig, title.upper()); fig.tight_layout(rect=(0, 0, 1, .94), pad=.8)
    temporary = Path(destination).with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=120); plt.close(fig); os.replace(temporary, destination)


def generate_rain_products(data, base_dir, local_tz):
    base = Path(base_dir)
    current = calculate_rain_stream(data)
    _write_json(current, base / "rain_evidence.json")
    history = _update_history(data, current, base / "rain_evidence_history.csv")
    confirmations_path = base / "rain_confirmations.csv"
    confirmations = pd.read_csv(confirmations_path) if confirmations_path.exists() else pd.DataFrame()
    _plot(history, base / "rain_evidence_24h.png", pd.Timedelta(hours=24), "Rain Evidence | Last 24 Hours", local_tz, confirmations)
    _plot(history, base / "rain_evidence_7d.png", pd.Timedelta(days=7), "Rain Evidence | Last 7 Days", local_tz, confirmations)
    return current


def record_rain_confirmation(base_dir, timestamp, raining=True, note=""):
    path = Path(base_dir) / "rain_confirmations.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["Timestamp", "Raining", "Source", "Note"])
    row = pd.DataFrame([{"Timestamp": pd.Timestamp(timestamp).isoformat(), "Raining": bool(raining),
                         "Source": "Human observation", "Note": note}])
    combined = pd.concat([old, row], ignore_index=True).drop_duplicates("Timestamp", keep="last")
    temporary = path.with_suffix(".csv.tmp"); combined.to_csv(temporary, index=False); os.replace(temporary, path)
