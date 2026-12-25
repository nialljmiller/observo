#!/usr/bin/env python3
"""Process and plot dynamic Tempestas weather-station data.

The stream stores a dynamic set of GPIO-identified DHT22 sensors and a BME280
(with historical BME680 compatibility), their available-sensor combination,
pressure/altitude, optional historical BME680 gas, and camera metadata. ``Ambient_*`` remains the current
station-level/default value chosen by the Pi.

Unavailable sensors remain unavailable: this processor never fabricates
environmental measurements, and failure of one sensor does not stop products
from the others being updated. UTC measurements are displayed in
America/New_York.
"""

import csv
import json
import logging
import math
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from PIL import Image, ImageDraw, ImageFont
from zoneinfo import ZoneInfo

from plot_theme import (
    COLORS, MODEL_COLORS, SENSOR_COLORS, add_figure_header,
    apply_weather_plot_theme,
)

apply_weather_plot_theme()

from weather_forcast import (
    BASELINE_MODELS, ImplausibleForecast, InsufficientForecastData, WeatherForecaster, pick_device,
)
from forecast_verification import (
    archive_candidate_forecasts,
    generate_verification_products,
    verify_matured_forecasts,
)
from storm_warning import generate_storm_warning_products
from rain_detection import generate_rain_products
from epaper_page import update_epaper
from weather_schema import (
    WEATHER_COLUMNS,
    WEATHER_NUMERIC_COLUMNS,
    WEATHER_COMMON_PREFIX,
    WEATHER_COMMON_SUFFIX,
    canonical_weather_columns,
    dht_detail_columns,
    repair_combined_sensor_values,
    normalize_environmental_sensor_columns,
)

try:
    import bird_detection
except Exception as exc:
    bird_detection = None
    _BIRD_IMPORT_ERROR = exc
else:
    _BIRD_IMPORT_ERROR = None

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

BASE_DIR = "/media/data/weather_station"
MASTER_FILE = os.path.join(BASE_DIR, "all_data.csv")
MASTER_FILE_JSON = os.path.join(BASE_DIR, "all_data.json")
PREDICT_FILE = os.path.join(BASE_DIR, "predictions.csv")
MODEL_FILE = os.path.join(BASE_DIR, "weather_model_v4_dense_multihorizon.pkl")
FORECAST_REPORT_FILE = os.path.join(BASE_DIR, "weather_model_v4_dense_multihorizon_report.json")
FORECAST_LOSS_PLOT = os.path.join(BASE_DIR, "forecast_loss_plot.png")
FORECAST_DIAGNOSTIC_PLOT = os.path.join(BASE_DIR, "forecast_diagnostic_10h.png")
FORECAST_ARCHIVE_FILE = os.path.join(BASE_DIR, "forecast_history.csv")
FORECAST_VERIFICATION_FILE = os.path.join(BASE_DIR, "forecast_verification.csv")
FORECAST_METRICS_FILE = os.path.join(BASE_DIR, "forecast_verification_metrics.json")
FORECAST_SKILL_PLOT = os.path.join(BASE_DIR, "forecast_verification_skill.png")
FORECAST_SCATTER_PLOT = os.path.join(BASE_DIR, "forecast_verification_scatter.png")
FORECAST_LEADERBOARD_PLOT = os.path.join(BASE_DIR, "forecast_model_leaderboard.png")
FORECAST_COVERAGE_PLOT = os.path.join(BASE_DIR, "forecast_interval_coverage.png")
IMAGE_DIR = os.path.join(BASE_DIR, "images")
HOURLY_VIDEO = os.path.join(BASE_DIR, "hourly_timelapse.webm")
DAILY_VIDEO = os.path.join(BASE_DIR, "daily_timelapse.webm")
THERMODYNAMIC_VIDEO = os.path.join(BASE_DIR, "thermodynamic_state_space.webm")
FFMPEG = "/usr/bin/ffmpeg"
PI_SYSTEM_FILE = os.path.join(BASE_DIR, "all_system_data.csv")
SERVER_STATS_FILE = os.path.join(BASE_DIR, "cirrus_system_stats.csv")

LOCAL_TZ = ZoneInfo("America/New_York")
SMOOTH_WINDOW = "5min"
HUMIDITY_SMOOTH_WINDOW = "5min"
MAX_CAMERA_LUX_AGE_S = 15 * 60

TIME_SPANS = {
    "1_month": timedelta(weeks=4),
    "1_week": timedelta(weeks=1),
    "1_day": timedelta(days=1),
    "1_hour": timedelta(hours=1),
    "10_minutes": timedelta(minutes=10),
}

THERMODYNAMIC_VIDEO_MAX_AGE = timedelta(hours=6)

# Every candidate is issued and archived on every run, in this order.
FORECAST_MODELS = ("persistence", "seasonal", "ridge", "tree", "tcn")
# A model is preferred over persistence only while its live 7-day combined
# skill (MAE relative to persistence) is below this.
LIVE_SKILL_LIMIT = 0.98
# Temporary pin (approved by Nill on 2026-11-24). The tcn/ridge rows issued
# 2026-11-18 14:55 - 2026-11-22 03:00 UTC are being removed from the ledgers;
# until 7 days of forecasts from the fixed code (first issued 2026-11-22 03:00
# UTC) have been verified, the 7-day ranking would rest on pre-failure rows
# only. Until then "tree" is published regardless of the ranking; afterwards
# the live selection applies again without any change here.
PINNED_FORECAST_MODEL = "tree"
PINNED_FORECAST_MODEL_UNTIL = datetime(2026, 11, 29, 3, 0, tzinfo=timezone.utc)


def _stream_webm_frames(frames, output_path: str, size: tuple[int, int], fps: float) -> int:
    """Encode fixed-size RGB PIL frames without retaining them in memory."""
    if not os.path.exists(FFMPEG):
        raise RuntimeError(f"System FFmpeg not found at {FFMPEG}")
    width, height = size
    temporary = f"{output_path}.tmp.webm"
    command = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-", "-an", "-c:v", "libvpx-vp9",
        "-deadline", "realtime", "-cpu-used", "5", "-crf", "34", "-b:v", "0",
        "-row-mt", "1", "-pix_fmt", "yuv420p", temporary,
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    count = 0
    try:
        for frame in frames:
            if frame.size != size:
                raise ValueError(f"WebM frame size {frame.size} != expected {size}")
            process.stdin.write(frame.convert("RGB").tobytes())
            count += 1
        process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", errors="replace")
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(f"FFmpeg WebM encoding failed: {stderr.strip()}")
        if count < 2:
            raise ValueError("At least two frames are required for a timelapse")
        os.replace(temporary, output_path)
        return count
    except Exception:
        if process.poll() is None:
            process.kill()
            process.wait()
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def generate_thermodynamic_state_video(data: pd.DataFrame, output_path: str) -> None:
    """Render the last 30 days of temperature, humidity and pressure in 3-D."""
    if os.path.exists(output_path):
        age = datetime.now(timezone.utc) - datetime.fromtimestamp(
            os.path.getmtime(output_path), tz=timezone.utc
        )
        if age < THERMODYNAMIC_VIDEO_MAX_AGE:
            return

    columns = [
        "Timestamp", "Ambient_Temperature_C", "Ambient_Humidity_percent",
        "Secondary_Pressure_hPa",
    ]
    points = data[columns].dropna().copy()
    if points.empty:
        raise ValueError("No complete temperature/humidity/pressure observations")
    cutoff = points["Timestamp"].max() - pd.Timedelta(days=30)
    points = points[points["Timestamp"] >= cutoff]
    if len(points) < 3:
        raise ValueError("Too few recent observations for thermodynamic state plot")
    if len(points) > 3000:
        indices = np.linspace(0, len(points) - 1, 3000, dtype=int)
        points = points.iloc[indices]

    temperature = points["Ambient_Temperature_C"].to_numpy()
    humidity = points["Ambient_Humidity_percent"].to_numpy()
    pressure = points["Secondary_Pressure_hPa"].to_numpy()
    recency = np.linspace(0.0, 1.0, len(points))

    fig = plt.figure(figsize=(9, 7), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        temperature, humidity, pressure, c=recency, cmap="winter",
        s=9, alpha=0.55, linewidths=0,
    )
    latest = ax.scatter(
        [temperature[-1]], [humidity[-1]], [pressure[-1]],
        color=COLORS["amber"], s=75, marker="*", label="Latest reading",
    )
    ax.set_xlabel("Temperature (°C)", labelpad=9)
    ax.set_ylabel("Relative humidity (%)", labelpad=9)
    ax.set_zlabel("Pressure (hPa)", labelpad=9)
    add_figure_header(fig, "WEATHER STATE SPACE  |  LATEST 30 DAYS")
    ax.legend(handles=[latest], loc="upper left")
    colorbar = fig.colorbar(scatter, ax=ax, shrink=0.66, pad=0.11)
    colorbar.set_label("Older → newer")

    def rotate(frame: int):
        ax.view_init(elev=24, azim=frame * 5)
        return (scatter, latest)

    try:
        fig.set_dpi(100)
        fig.set_size_inches(9, 7)

        def frames():
            for frame_number in range(72):
                rotate(frame_number)
                fig.canvas.draw()
                rgba = np.asarray(fig.canvas.buffer_rgba())
                yield Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")

        _stream_webm_frames(frames(), output_path, (900, 700), 12)
    finally:
        plt.close(fig)


def _safe_atomic_text_write(path: str, text: str) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_master_data(fp: str) -> pd.DataFrame:
    if not os.path.exists(fp):
        raise FileNotFoundError(fp)

    data = pd.read_csv(fp, on_bad_lines="warn")
    missing = [c for c in WEATHER_COMMON_PREFIX + WEATHER_COMMON_SUFFIX if c not in data.columns]
    if missing:
        raise ValueError(f"Master weather file missing canonical column(s): {missing}")

    columns = canonical_weather_columns(data.columns)
    unknown = [c for c in data.columns if c not in columns]
    if unknown:
        logging.warning("Ignoring unknown master weather columns: %s", unknown)
    data = data.reindex(columns=columns).copy()
    data["Timestamp"] = pd.to_datetime(data["Timestamp"], errors="coerce", utc=True)
    for col in [c for c in columns if c != "Timestamp"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = repair_combined_sensor_values(data)

    data = data.dropna(subset=["Timestamp"]).sort_values("Timestamp")
    data = data.drop_duplicates(subset=["Timestamp"], keep="last").reset_index(drop=True)
    return data


def materialize_dht_gpio_traces(data: pd.DataFrame) -> pd.DataFrame:
    """Create stable per-GPIO traces from discovery-order DHT slot columns."""
    data = data.copy()
    slots = sorted({int(c.split("_")[1]) for c in dht_detail_columns(data.columns)})
    gpios = set()
    for slot in slots:
        gpio = pd.to_numeric(data[f"DHT22_{slot}_GPIO"], errors="coerce")
        gpios.update(int(v) for v in gpio.dropna().unique() if float(v).is_integer())
    for gpio_number in sorted(gpios):
        for measure, suffix in (("Temperature_C", "Temperature_C"), ("Humidity_percent", "Humidity_percent")):
            output = pd.Series(np.nan, index=data.index, dtype=float)
            for slot in slots:
                identity = pd.to_numeric(data[f"DHT22_{slot}_GPIO"], errors="coerce")
                values = pd.to_numeric(data[f"DHT22_{slot}_{measure}"], errors="coerce")
                output = output.where(~((identity == gpio_number) & values.notna()), values)
            data[f"DHT_GPIO_{gpio_number}_{suffix}"] = output
    return data


def generate_json_from_data(data: pd.DataFrame, path: str) -> None:
    output = data.copy()
    output["Timestamp"] = output["Timestamp"].map(
        lambda x: x.isoformat() if pd.notna(x) else None
    )
    records = json.loads(output.to_json(orient="records"))
    _safe_atomic_text_write(path, json.dumps(records, separators=(",", ":")))


def _sensor_current(
    df: pd.DataFrame,
    column: str,
    *,
    max_age: str = "2min",
    window: str = "15min",
    min_count: int = 2,
) -> bool:
    """Return True only when a sensor has produced genuinely recent data.

    This intentionally measures *current* health rather than the fraction of valid
    values in several hours of history.  A failed sensor therefore goes offline
    quickly, and a recovered sensor comes back online after a couple of good rows.
    """
    if df.empty or column not in df.columns:
        return False

    latest_stream = df["Timestamp"].max()
    recent = df[df["Timestamp"] >= latest_stream - pd.Timedelta(window)]
    values = pd.to_numeric(recent[column], errors="coerce")
    valid_mask = values.notna()
    if int(valid_mask.sum()) < min_count:
        return False

    last_valid = recent.loc[valid_mask, "Timestamp"].max()
    return (latest_stream - last_valid) <= pd.Timedelta(max_age)


def check_sensor_validity(df: pd.DataFrame) -> dict:
    flags = {
        "ambient_temp": _sensor_current(df, "Ambient_Temperature_C"),
        "ambient_humidity": _sensor_current(df, "Ambient_Humidity_percent"),
        "combined_temp": _sensor_current(df, "Combined_Temperature_C"),
        "combined_humidity": _sensor_current(df, "Combined_Humidity_percent"),
        "dht22_temp": _sensor_current(df, "DHT22_Temperature_C"),
        "dht22_humidity": _sensor_current(df, "DHT22_Humidity_percent"),
        "secondary_temp": _sensor_current(df, "Secondary_Temperature_C"),
        "secondary_humidity": _sensor_current(df, "Secondary_Humidity_percent"),
        "secondary_pressure": _sensor_current(df, "Secondary_Pressure_hPa"),
        "secondary_altitude": _sensor_current(df, "Secondary_Altitude_m"),
        "camera_lux": _sensor_current(
            df, "Camera_Lux", max_age="15min", window="30min", min_count=1
        ),
    }
    flags["ambient"] = flags["ambient_temp"] and flags["ambient_humidity"]
    flags["dht22"] = flags["dht22_temp"] and flags["dht22_humidity"]
    flags["secondary"] = (
        flags["secondary_temp"]
        and flags["secondary_humidity"]
        and flags["secondary_pressure"]
    )

    for name, okay in flags.items():
        if name in {"ambient", "dht22", "secondary"}:
            continue
        logging.info("Sensor %-20s %s", name, "available" if okay else "unavailable")
    return flags


def _time_rolling_mean(data: pd.DataFrame, column: str, window: str) -> pd.Series:
    s = pd.Series(
        pd.to_numeric(data[column], errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(data["Timestamp"]),
    )
    return s.rolling(window=window, min_periods=1, center=True).mean().to_numpy()


def calculate_dew_point(temp_c, humidity):
    """Magnus dew point in °C from air temperature and RH."""
    t = np.asarray(temp_c, dtype=float)
    rh = np.asarray(humidity, dtype=float)
    out = np.full(np.broadcast(t, rh).shape, np.nan, dtype=float)
    valid = np.isfinite(t) & np.isfinite(rh) & (rh > 0) & (rh <= 100)
    if np.any(valid):
        a, b = 17.62, 243.12
        gamma = np.log(rh[valid] / 100.0) + (a * t[valid]) / (b + t[valid])
        out[valid] = (b * gamma) / (a - gamma)
    return out


def calculate_heat_index_c(temp_c, humidity):
    """NOAA/Rothfusz heat index, used only in its normal warm/humid domain."""
    t_c = np.asarray(temp_c, dtype=float)
    rh = np.asarray(humidity, dtype=float)
    t_f = t_c * 9.0 / 5.0 + 32.0
    result_f = t_f.copy()
    valid = np.isfinite(t_f) & np.isfinite(rh) & (t_f >= 80.0) & (rh >= 40.0)
    if np.any(valid):
        T = t_f[valid]
        H = rh[valid]
        hi = (
            -42.379
            + 2.04901523 * T
            + 10.14333127 * H
            - 0.22475541 * T * H
            - 0.00683783 * T**2
            - 0.05481717 * H**2
            + 0.00122874 * T**2 * H
            + 0.00085282 * T * H**2
            - 0.00000199 * T**2 * H**2
        )
        result_f[valid] = hi
    return (result_f - 32.0) * 5.0 / 9.0


def calculate_specific_humidity_gkg(temp_c, humidity, pressure_hpa):
    """Specific humidity in g/kg. Requires measured ambient pressure."""
    t = np.asarray(temp_c, dtype=float)
    rh = np.asarray(humidity, dtype=float)
    p = np.asarray(pressure_hpa, dtype=float)
    out = np.full(np.broadcast(t, rh, p).shape, np.nan, dtype=float)
    valid = (
        np.isfinite(t)
        & np.isfinite(rh)
        & np.isfinite(p)
        & (rh > 0)
        & (rh <= 100)
        & (p > 0)
    )
    if np.any(valid):
        es = 6.112 * np.exp((17.62 * t[valid]) / (243.12 + t[valid]))
        e = (rh[valid] / 100.0) * es
        denom = p[valid] - 0.378 * e
        good = denom > 0
        vals = np.full_like(e, np.nan)
        vals[good] = 1000.0 * 0.622 * e[good] / denom[good]
        out[valid] = vals
    return out


def calculate_absolute_humidity_gm3(temp_c, humidity):
    """Absolute humidity in g/m³ from air temperature and relative humidity."""
    t = np.asarray(temp_c, dtype=float)
    rh = np.asarray(humidity, dtype=float)
    out = np.full(np.broadcast(t, rh).shape, np.nan, dtype=float)
    valid = np.isfinite(t) & np.isfinite(rh) & (rh >= 0) & (rh <= 100)
    if np.any(valid):
        vapor_pressure = (rh[valid] / 100.0) * 6.112 * np.exp(
            (17.62 * t[valid]) / (243.12 + t[valid])
        )
        out[valid] = 216.7 * vapor_pressure / (t[valid] + 273.15)
    return out


def calculate_vpd_kpa(temp_c, humidity):
    """Ambient vapor-pressure deficit in kPa."""
    t = np.asarray(temp_c, dtype=float)
    rh = np.asarray(humidity, dtype=float)
    out = np.full(np.broadcast(t, rh).shape, np.nan, dtype=float)
    valid = np.isfinite(t) & np.isfinite(rh) & (rh >= 0) & (rh <= 100)
    if np.any(valid):
        saturation_kpa = 0.6108 * np.exp(
            (17.27 * t[valid]) / (t[valid] + 237.3)
        )
        out[valid] = saturation_kpa * (1.0 - rh[valid] / 100.0)
    return out


def calculate_wet_bulb_c(temp_c, humidity):
    """Stull wet-bulb approximation in °C for ordinary surface conditions."""
    t = np.asarray(temp_c, dtype=float)
    rh = np.asarray(humidity, dtype=float)
    out = np.full(np.broadcast(t, rh).shape, np.nan, dtype=float)
    valid = np.isfinite(t) & np.isfinite(rh) & (rh >= 5) & (rh <= 99)
    if np.any(valid):
        tv, rv = t[valid], rh[valid]
        out[valid] = (
            tv * np.arctan(0.151977 * np.sqrt(rv + 8.313659))
            + np.arctan(tv + rv)
            - np.arctan(rv - 1.676331)
            + 0.00391838 * rv**1.5 * np.arctan(0.023101 * rv)
            - 4.686035
        )
    return out


def _change_over_time(data, column, period):
    """Change from the closest observation near ``period`` ago."""
    current = data[["Timestamp", column]].copy().sort_values("Timestamp")
    current[column] = pd.to_numeric(current[column], errors="coerce")
    target = current[["Timestamp"]].copy()
    target["lookup"] = target["Timestamp"] - pd.Timedelta(period)
    past = current.rename(columns={"Timestamp": "past_time", column: "past_value"})
    matched = pd.merge_asof(
        target.sort_values("lookup"), past, left_on="lookup", right_on="past_time",
        direction="nearest", tolerance=pd.Timedelta(period) * 0.20,
    ).sort_index()
    return current[column].to_numpy() - matched["past_value"].to_numpy()


def derive_metrics(data: pd.DataFrame, flags: dict) -> pd.DataFrame:
    data = materialize_dht_gpio_traces(data)
    data.replace([np.inf, -np.inf], np.nan, inplace=True)

    smooth_columns = [
        "Ambient_Temperature_C",
        "Ambient_Humidity_percent",
        "Combined_Temperature_C",
        "Combined_Humidity_percent",
        "DHT22_Temperature_C",
        "DHT22_Humidity_percent",
        "BME680_Temperature_C",
        "BME680_Humidity_percent",
        "BME680_Pressure_hPa",
        "BME680_Altitude_m",
        "BME280_Temperature_C",
        "BME280_Humidity_percent",
        "BME280_Pressure_hPa",
        "BME280_Altitude_m",
        "Secondary_Temperature_C",
        "Secondary_Humidity_percent",
        "Secondary_Pressure_hPa",
        "Secondary_Altitude_m",
        "Camera_Lux",
    ]
    smooth_columns.extend(c for c in data.columns if c.startswith("DHT_GPIO_"))
    for col in smooth_columns:
        if col not in data.columns:
            continue
        data[f"{col}_Smoothed"] = _time_rolling_mean(
            data,
            col,
            HUMIDITY_SMOOTH_WINDOW if "Humidity" in col else SMOOTH_WINDOW,
        )

    camera_age = pd.to_numeric(data["Camera_Lux_Age_s"], errors="coerce")
    data["Camera_Lux_Recent"] = data["Camera_Lux"].where(
        camera_age.notna() & (camera_age <= MAX_CAMERA_LUX_AGE_S)
    )
    data["Camera_Lux_Recent_Smoothed"] = _time_rolling_mean(
        data.assign(Camera_Lux_Recent=data["Camera_Lux_Recent"]),
        "Camera_Lux_Recent",
        SMOOTH_WINDOW,
    )

    data["Median_Temperature_C"] = data["Ambient_Temperature_C"]
    data["Median_Temperature_F"] = data["Ambient_Temperature_C"] * 9.0 / 5.0 + 32.0

    # Derived quantities always follow the station-level Ambient_* policy. If
    # Combined_* is promoted on the Pi later, no server-side redesign is needed.
    data["Dew_Point_C"] = calculate_dew_point(
        data["Ambient_Temperature_C"].to_numpy(),
        data["Ambient_Humidity_percent"].to_numpy(),
    )
    data["Heat_Index_C"] = calculate_heat_index_c(
        data["Ambient_Temperature_C"].to_numpy(),
        data["Ambient_Humidity_percent"].to_numpy(),
    )
    data["Specific_Humidity_gkg"] = calculate_specific_humidity_gkg(
        data["Ambient_Temperature_C"].to_numpy(),
        data["Ambient_Humidity_percent"].to_numpy(),
        data["Secondary_Pressure_hPa"].to_numpy(),
    )
    data["Absolute_Humidity_gm3"] = calculate_absolute_humidity_gm3(
        data["Ambient_Temperature_C"].to_numpy(),
        data["Ambient_Humidity_percent"].to_numpy(),
    )
    data["VPD_kPa"] = calculate_vpd_kpa(
        data["Ambient_Temperature_C"].to_numpy(),
        data["Ambient_Humidity_percent"].to_numpy(),
    )
    data["Wet_Bulb_C"] = calculate_wet_bulb_c(
        data["Ambient_Temperature_C"].to_numpy(),
        data["Ambient_Humidity_percent"].to_numpy(),
    )
    data["Dew_Point_Depression_C"] = (
        data["Ambient_Temperature_C"] - data["Dew_Point_C"]
    )
    data["Pressure_Change_1h_hPa"] = _change_over_time(
        data, "Secondary_Pressure_hPa", "1h"
    )
    data["Pressure_Change_3h_hPa"] = _change_over_time(
        data, "Secondary_Pressure_hPa", "3h"
    )
    data["Temperature_Disagreement_C"] = (
        data["DHT22_Temperature_C"] - data["Secondary_Temperature_C"]
    )
    data["Humidity_Disagreement_pct"] = (
        data["DHT22_Humidity_percent"] - data["Secondary_Humidity_percent"]
    )

    # These are transparent indicators, not meteorological forecasts: 0 low,
    # 1 watch, 2 elevated. They intentionally depend only on station readings.
    depression = data["Dew_Point_Depression_C"]
    rh = data["Ambient_Humidity_percent"]
    temp = data["Ambient_Temperature_C"]
    data["Fog_Risk_Level"] = np.select(
        [(depression <= 1.0) & (rh >= 95), (depression <= 2.5) & (rh >= 90)],
        [2.0, 1.0], default=0.0,
    )
    data["Frost_Risk_Level"] = np.select(
        [(temp <= 1.0) & (data["Dew_Point_C"] <= 0),
         (temp <= 3.0) & (data["Dew_Point_C"] <= 1.0)],
        [2.0, 1.0], default=0.0,
    )
    recent_lux = pd.to_numeric(data["Camera_Lux_Recent"], errors="coerce")
    data["Daylight_State"] = np.where(
        recent_lux.notna(), (recent_lux >= 100.0).astype(float), np.nan
    )
    sample_seconds = data["Timestamp"].diff().dt.total_seconds().clip(0, 600).fillna(0)
    lit_seconds = sample_seconds.where(data["Daylight_State"] == 1.0, 0.0)
    local_dates = data["Timestamp"].dt.tz_convert(LOCAL_TZ).dt.date
    data["Photoperiod_Hours"] = lit_seconds.groupby(local_dates).cumsum() / 3600.0

    data["Dew_Point_C_Smoothed"] = _time_rolling_mean(
        data, "Dew_Point_C", SMOOTH_WINDOW
    )
    data["Heat_Index_C_Smoothed"] = _time_rolling_mean(
        data, "Heat_Index_C", SMOOTH_WINDOW
    )
    data["Specific_Humidity_gkg_Smoothed"] = _time_rolling_mean(
        data, "Specific_Humidity_gkg", SMOOTH_WINDOW
    )
    for column in [
        "Absolute_Humidity_gm3", "VPD_kPa", "Wet_Bulb_C",
        "Dew_Point_Depression_C", "Temperature_Disagreement_C",
        "Humidity_Disagreement_pct",
    ]:
        data[f"{column}_Smoothed"] = _time_rolling_mean(data, column, SMOOTH_WINDOW)
    return data


def _dead_sensor_notice(ax, text):
    ax.text(
        0.5,
        0.5,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=11,
        color=COLORS["muted"],
        bbox=dict(boxstyle="square,pad=0.4", facecolor=COLORS["panel_alt"], alpha=0.95),
    )
    ax.set_xticks([])
    ax.set_yticks([])


def _configure_time_axis(ax, span: timedelta):
    if span <= timedelta(hours=2):
        fmt = "%H:%M"
    elif span <= timedelta(days=2):
        fmt = "%m-%d\n%H:%M"
    else:
        fmt = "%m-%d"
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt, tz=LOCAL_TZ))
    ax.tick_params(axis="x", rotation=30)


def _safe_set_ylim(ax, series_list, pad_frac=0.07, minimum_pad=0.2):
    arrays = []
    for s in series_list:
        vals = pd.to_numeric(pd.Series(s), errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            arrays.append(vals)
    if not arrays:
        return
    vals = np.concatenate(arrays)
    low, high = float(np.min(vals)), float(np.max(vals))
    pad = max((high - low) * pad_frac, minimum_pad)
    ax.set_ylim(low - pad, high + pad)


def _add_fahrenheit_axis(ax, *, difference=False):
    """Add a linked Fahrenheit scale without duplicating plotted data."""
    if difference:
        to_f = lambda c: c * 9.0 / 5.0
        to_c = lambda f: f * 5.0 / 9.0
        label = "Temperature difference (°F)"
    else:
        to_f = lambda c: c * 9.0 / 5.0 + 32.0
        to_c = lambda f: (f - 32.0) * 5.0 / 9.0
        label = "°F"
    fahrenheit_ax = ax.secondary_yaxis("right", functions=(to_f, to_c))
    fahrenheit_ax.set_ylabel(label)
    return fahrenheit_ax


MAX_PLOT_ROWS = 10_000


def _thin_for_plot(data: pd.DataFrame) -> pd.DataFrame:
    """Every n-th row (at most about MAX_PLOT_ROWS), always including the last,
    plus every row around a fog or frost level change so no short event is lost.

    The curves are 5-minute means of 30-second rows on figures 1,800 pixels
    wide; for the month plots n is 8, so a spike in a mean may be drawn lower.
    """
    step = math.ceil(len(data) / MAX_PLOT_ROWS)
    if step <= 1:
        return data
    keep = np.zeros(len(data), dtype=bool)
    keep[::-step] = True
    for column in ("Fog_Risk_Level", "Frost_Risk_Level"):
        if column in data:
            changed = np.flatnonzero(np.diff(data[column].to_numpy(dtype=float)))
            keep[changed] = True
            keep[changed + 1] = True
    return data[keep]


def _prepare_prediction_overlay(predict_data: pd.DataFrame, last_real_timestamp) -> pd.DataFrame:
    if predict_data is None or predict_data.empty:
        return pd.DataFrame(columns=["Timestamp", "Predicted_Temperature_C"])
    p = predict_data.copy()
    p["Timestamp"] = pd.to_datetime(p["Timestamp"], errors="coerce", utc=True)
    for column in [
        "Predicted_Temperature_C", "Temperature_Lower_C", "Temperature_Upper_C",
        "Predicted_Humidity_percent", "Humidity_Lower_percent", "Humidity_Upper_percent",
    ]:
        if column in p:
            p[column] = pd.to_numeric(p[column], errors="coerce")
    p = p.dropna(subset=["Timestamp", "Predicted_Temperature_C"])
    p = p[p["Timestamp"] > last_real_timestamp]
    return p.sort_values("Timestamp")


def generate_plots(data, predict_data, output_path, title, out_of_date_flag, flags):
    if data.empty:
        logging.warning("No data for plot %s", output_path)
        return

    data = data.copy()
    span = max(
        data["Timestamp"].iloc[-1] - data["Timestamp"].iloc[0],
        pd.Timedelta(minutes=1),
    )
    prediction = _prepare_prediction_overlay(
        predict_data, data["Timestamp"].iloc[-1]
    )
    forecast_model = (
        str(prediction["Model"].iloc[0])
        if not prediction.empty and "Model" in prediction else ""
    )
    forecast_color = MODEL_COLORS.get(forecast_model, COLORS["magenta"])
    # Preserve short-range plot scales. The 10-minute panel remains observed
    # data only; the one-hour panel gets exactly ten forecast minutes.
    if span <= pd.Timedelta(minutes=20):
        prediction = prediction.iloc[0:0]
    elif span <= pd.Timedelta(minutes=90):
        prediction = prediction[
            prediction["Timestamp"] <= data["Timestamp"].iloc[-1] + pd.Timedelta(minutes=10)
        ]
    else:
        prediction = prediction[
            prediction["Timestamp"] <= data["Timestamp"].iloc[-1] + pd.Timedelta(hours=5)
        ]

    def has_data(column):
        return column in data.columns and pd.to_numeric(
            data[column], errors="coerce"
        ).notna().any()

    fig = plt.figure(figsize=(15, 11.5))
    grid = fig.add_gridspec(3, 2)
    axs = np.empty((3, 2), dtype=object)
    axs[0, 0] = fig.add_subplot(grid[0, :])
    axs[0, 1] = None
    axs[1, 0] = fig.add_subplot(grid[1, 0])
    axs[1, 1] = fig.add_subplot(grid[1, 1])
    axs[2, 0] = fig.add_subplot(grid[2, 0])
    axs[2, 1] = fig.add_subplot(grid[2, 1])

    # 1. Temperature: individual DHTs, ensemble, truthful BME-era traces, combined.
    ax = axs[0, 0]
    plotted = False
    if has_data("DHT22_Temperature_C_Smoothed"):
        ax.plot(
            data["Timestamp"], data["DHT22_Temperature_C_Smoothed"],
            linewidth=1.6, alpha=0.9, color=SENSOR_COLORS["dht_ensemble"], label="DHT22",
        )
        plotted = True
    for column in sorted(c for c in data.columns if c.startswith("DHT_GPIO_") and c.endswith("_Temperature_C_Smoothed")):
        gpio = column.split("_")[2]
        if has_data(column):
            ax.plot(data["Timestamp"], data[column], linewidth=1.2, alpha=0.85,
                    color=SENSOR_COLORS.get(f"dht_gpio_{gpio}", COLORS["green"]), label=f"DHT BCM GPIO {gpio}")
            plotted = True
    for model in ("BME280", "BME680"):
        column = f"{model}_Temperature_C_Smoothed"
        if has_data(column):
            ax.plot(data["Timestamp"], data[column], linewidth=1.6, alpha=0.9,
                    color=SENSOR_COLORS[model.lower()], label=model)
            plotted = True
    if has_data("Combined_Temperature_C_Smoothed"):
        ax.plot(
            data["Timestamp"], data["Combined_Temperature_C_Smoothed"],
            linewidth=2.6, color=SENSOR_COLORS["combined"], label="Combined candidate",
        )
        plotted = True

    if not prediction.empty and has_data("Ambient_Temperature_C"):
        valid_temp = pd.to_numeric(
            data["Ambient_Temperature_C"], errors="coerce"
        ).dropna()
        if not valid_temp.empty:
            idx = valid_temp.index[-1]
            p = pd.concat(
                [
                    pd.DataFrame({
                        "Timestamp": [data.loc[idx, "Timestamp"]],
                        "Predicted_Temperature_C": [valid_temp.iloc[-1]],
                    }),
                    prediction,
                ],
                ignore_index=True,
            )
            ax.plot(
                p["Timestamp"], p["Predicted_Temperature_C"],
                linestyle="--", color=forecast_color,
                label=f"{forecast_model or 'Direct'} 5-minute forecast",
            )
            if {"Temperature_Lower_C", "Temperature_Upper_C"}.issubset(prediction):
                ax.fill_between(
                    prediction["Timestamp"], prediction["Temperature_Lower_C"],
                    prediction["Temperature_Upper_C"], alpha=0.14,
                    color=forecast_color,
                    label="80% forecast interval",
                )
            plotted = True

    if plotted:
        ax.set_ylabel("°C")
        _add_fahrenheit_axis(ax)
        ax.legend(loc="best")
        _safe_set_ylim(
            ax,
            [
                data["DHT22_Temperature_C"],
                data.get("Secondary_Temperature_C"),
                data["Combined_Temperature_C"],
            ],
        )
    else:
        _dead_sensor_notice(ax, "No temperature measurements")
    ax.set_title("Temperature — Individual DHTs, Ensemble, BME and Combined")
    ax.grid(alpha=0.3)

    # 2. Relative humidity, retaining truthful labels across BME hardware eras.
    ax = axs[1, 0]
    plotted = False
    if has_data("DHT22_Humidity_percent_Smoothed"):
        ax.plot(
            data["Timestamp"], data["DHT22_Humidity_percent_Smoothed"],
            linewidth=1.6, alpha=0.9, color=SENSOR_COLORS["dht_ensemble"], label="DHT22",
        )
        plotted = True
    for column in sorted(c for c in data.columns if c.startswith("DHT_GPIO_") and c.endswith("_Humidity_percent_Smoothed")):
        gpio = column.split("_")[2]
        if has_data(column):
            ax.plot(data["Timestamp"], data[column], linewidth=1.2, alpha=0.85,
                    color=SENSOR_COLORS.get(f"dht_gpio_{gpio}", COLORS["green"]), label=f"DHT BCM GPIO {gpio}")
            plotted = True
    for model in ("BME280", "BME680"):
        column = f"{model}_Humidity_percent_Smoothed"
        if has_data(column):
            ax.plot(data["Timestamp"], data[column], linewidth=1.6, alpha=0.9,
                    color=SENSOR_COLORS[model.lower()], label=model)
            plotted = True
    if has_data("Combined_Humidity_percent_Smoothed"):
        ax.plot(
            data["Timestamp"], data["Combined_Humidity_percent_Smoothed"],
            linewidth=2.6, color=SENSOR_COLORS["combined"], label="Combined candidate",
        )
        plotted = True
    if not prediction.empty and "Predicted_Humidity_percent" in prediction:
        valid_humidity = pd.to_numeric(
            data["Ambient_Humidity_percent"], errors="coerce"
        ).dropna()
        if not valid_humidity.empty:
            humidity_forecast = pd.concat([
                pd.DataFrame({
                    "Timestamp": [data.loc[valid_humidity.index[-1], "Timestamp"]],
                    "Predicted_Humidity_percent": [valid_humidity.iloc[-1]],
                }),
                prediction[["Timestamp", "Predicted_Humidity_percent"]],
            ], ignore_index=True)
            ax.plot(
                humidity_forecast["Timestamp"],
                humidity_forecast["Predicted_Humidity_percent"],
                linestyle="--", color=forecast_color,
                label=f"{forecast_model or 'Direct'} 5-minute forecast",
            )
            if {"Humidity_Lower_percent", "Humidity_Upper_percent"}.issubset(prediction):
                ax.fill_between(
                    prediction["Timestamp"], prediction["Humidity_Lower_percent"],
                    prediction["Humidity_Upper_percent"], alpha=0.14,
                    color=forecast_color,
                    label="80% forecast interval",
                )
            plotted = True
    if plotted:
        ax.set_ylim(0, 100)
        ax.set_ylabel("% RH")
        ax.legend(loc="best")
    else:
        _dead_sensor_notice(ax, "No humidity measurements")
    ax.set_title("Relative Humidity — Individual DHTs, Ensemble, BME and Combined")
    ax.grid(alpha=0.3)

    # 3. Normalized pressure; the label states which real sensor contributed.
    ax = axs[1, 1]
    if has_data("Secondary_Pressure_hPa_Smoothed"):
        ax.plot(
            data["Timestamp"], data["Secondary_Pressure_hPa"],
            alpha=0.22, color=COLORS["muted"], label="Raw",
        )
        ax.plot(
            data["Timestamp"], data["Secondary_Pressure_hPa_Smoothed"],
            linewidth=2, color=SENSOR_COLORS["pressure"], label="BME280 / historical BME680",
        )
        ax.set_ylabel("hPa")
        ax.legend(loc="best")
        _safe_set_ylim(ax, [data["Secondary_Pressure_hPa"]], minimum_pad=0.5)
    else:
        _dead_sensor_notice(ax, "Environmental-sensor pressure unavailable")
    ax.set_title("Barometric Pressure")
    ax.grid(alpha=0.3)

    # 4. Camera lux metadata.
    ax = axs[2, 0]
    if data["Camera_Lux_Recent"].notna().any():
        ax.plot(data["Timestamp"], data["Camera_Lux_Recent"], alpha=0.22,
                color=COLORS["muted"])
        ax.plot(
            data["Timestamp"], data["Camera_Lux_Recent_Smoothed"],
            linewidth=2, color=SENSOR_COLORS["camera"], label="Camera metadata",
        )
        ax.set_ylabel("Lux (camera metadata)")
        ax.legend(loc="best")
        positive = data["Camera_Lux_Recent"].dropna()
        if len(positive) and (positive > 0).all():
            ax.set_yscale("log")
        camera_change = pd.Timestamp("2026-09-15T20:24:42Z")
        if data["Timestamp"].min() <= camera_change <= data["Timestamp"].max():
            ax.axvline(camera_change, color=COLORS["violet"], linestyle="--", linewidth=1.3,
                       label="Camera upgraded: OV5647 → IMX477")
            ax.legend(loc="best")
    else:
        _dead_sensor_notice(ax, "No recent camera lux metadata")
    ax.set_title("Camera-Reported Light Level")
    ax.grid(alpha=0.3)

    # 5. Pressure-derived altitude (a measured-pressure product reported by the sensor).
    ax = axs[2, 1]
    if has_data("Secondary_Altitude_m_Smoothed"):
        ax.plot(
            data["Timestamp"], data["Secondary_Altitude_m_Smoothed"],
            color=SENSOR_COLORS["altitude"],
            label="Pressure-derived altitude (BME280 / historical BME680)",
        )
        ax.set_ylabel("m")
        ax.legend(loc="best")
    else:
        _dead_sensor_notice(ax, "Pressure-derived altitude unavailable")
    ax.set_title("Pressure-Derived Altitude")
    ax.grid(alpha=0.3)

    for ax in (axis for axis in axs.flat if axis is not None):
        if ax.has_data():
            _configure_time_axis(ax, span.to_pytimedelta())

    latest_local = data["Timestamp"].iloc[-1].tz_convert(LOCAL_TZ)
    add_figure_header(
        fig, f"{title.upper()}  |  UPDATED {latest_local:%Y-%m-%d %H:%M:%S %Z}",
    )
    if out_of_date_flag:
        fig.text(
            0.5, 0.5, "DATA STREAM STALE",
            ha="center", va="center", fontsize=48, alpha=0.12, rotation=30,
        )
    fig.tight_layout(rect=(0, 0, 1, 0.945), pad=0.7)
    tmp = f"{output_path}.tmp.png"
    fig.savefig(tmp, dpi=120)
    plt.close(fig)
    os.replace(tmp, output_path)


def generate_derived_plots(data, output_path, title, out_of_date_flag):
    """Render calculations separately from directly measured quantities."""
    if data.empty:
        logging.warning("No data for derived plot %s", output_path)
        return

    span = max(
        data["Timestamp"].iloc[-1] - data["Timestamp"].iloc[0],
        pd.Timedelta(minutes=1),
    )
    fig = plt.figure(figsize=(15, 18))
    grid = fig.add_gridspec(5, 2)
    axs = np.empty((5, 2), dtype=object)
    for row in range(4):
        for column in range(2):
            axs[row, column] = fig.add_subplot(grid[row, column])
    axs[4, 0] = fig.add_subplot(grid[4, :])
    axs[4, 1] = None

    def draw(
        ax, columns, labels, ylabel, panel_title, *, zero_line=False,
        fahrenheit=None,
    ):
        plotted = False
        for column, label in zip(columns, labels):
            if column in data and pd.to_numeric(data[column], errors="coerce").notna().any():
                ax.plot(data["Timestamp"], data[column], linewidth=1.8, label=label)
                plotted = True
        if plotted:
            ax.set_ylabel(ylabel)
            if fahrenheit is not None:
                _add_fahrenheit_axis(ax, difference=(fahrenheit == "difference"))
            ax.legend(loc="best")
            if zero_line:
                ax.axhline(0, color=COLORS["muted"], linewidth=0.8, alpha=0.7)
        else:
            _dead_sensor_notice(ax, f"{panel_title} unavailable")
        ax.set_title(panel_title)
        ax.grid(alpha=0.3)

    draw(axs[0, 0], ["VPD_kPa_Smoothed"], ["VPD"], "kPa", "Vapor-Pressure Deficit")
    draw(
        axs[0, 1], ["Wet_Bulb_C_Smoothed", "Dew_Point_C_Smoothed"],
        ["Wet bulb", "Dew point"], "°C", "Wet-Bulb and Dew-Point Temperature",
        fahrenheit="absolute",
    )
    draw(
        axs[1, 0], ["Absolute_Humidity_gm3_Smoothed", "Specific_Humidity_gkg_Smoothed"],
        ["Absolute humidity", "Specific humidity"], "g/m³ or g/kg",
        "Atmospheric Moisture Content",
    )
    draw(
        axs[1, 1], ["Dew_Point_Depression_C_Smoothed"],
        ["Air temperature − dew point"], "°C", "Dew-Point Depression",
        fahrenheit="difference",
    )
    draw(
        axs[2, 0], ["Pressure_Change_1h_hPa", "Pressure_Change_3h_hPa"],
        ["1-hour change", "3-hour change"], "hPa", "Pressure Tendency",
        zero_line=True,
    )
    draw(
        axs[2, 1], ["Temperature_Disagreement_C_Smoothed", "Humidity_Disagreement_pct_Smoothed"],
        ["Temperature difference (°C)", "Humidity difference (% RH)"],
        "°C / % RH", "DHT22 Ensemble Minus Secondary Sensor", zero_line=True,
        fahrenheit="difference",
    )
    ax = axs[3, 0]
    if data[["Fog_Risk_Level", "Frost_Risk_Level"]].notna().any().any():
        ax.step(data["Timestamp"], data["Fog_Risk_Level"], where="post", label="Fog risk")
        ax.step(data["Timestamp"], data["Frost_Risk_Level"], where="post", label="Frost risk")
        ax.set_yticks([0, 1, 2], ["Low", "Watch", "Elevated"])
        ax.set_ylim(-0.1, 2.1)
        ax.legend(loc="best")
    else:
        _dead_sensor_notice(ax, "Risk indicators unavailable")
    ax.set_title("Station-Based Fog and Frost Indicators")
    ax.grid(alpha=0.3)

    draw(
        axs[3, 1], ["Heat_Index_C_Smoothed"], ["Heat index / air temperature"],
        "°C", "Heat Index", fahrenheit="absolute",
    )
    draw(
        axs[4, 0], ["Photoperiod_Hours"], ["Accumulated observed daylight"],
        "hours today", "Observed Photoperiod (Camera Lux)",
    )

    for ax in (axis for axis in axs.flat if axis is not None):
        if ax.has_data():
            _configure_time_axis(ax, span.to_pytimedelta())
    latest_local = data["Timestamp"].iloc[-1].tz_convert(LOCAL_TZ)
    add_figure_header(
        fig, f"{title.upper()}  |  UPDATED {latest_local:%Y-%m-%d %H:%M:%S %Z}",
    )
    fig.text(
        0.5, 0.006,
        "Fog/frost levels are sensor-based indicators, not forecasts.",
        ha="center", fontsize=9, color=COLORS["muted"],
    )
    if out_of_date_flag:
        fig.text(0.5, 0.5, "DATA STREAM STALE", ha="center", va="center",
                 fontsize=48, alpha=0.12, rotation=30)
    fig.tight_layout(rect=(0, 0.02, 1, 0.945), pad=0.7)
    tmp = f"{output_path}.tmp.png"
    fig.savefig(tmp, dpi=120)
    plt.close(fig)
    os.replace(tmp, output_path)


def generate_summary_plot(data, output_path, flags):
    if data.empty:
        return
    recent = data[
        data["Timestamp"] >= data["Timestamp"].max() - pd.Timedelta(hours=24)
    ].copy()
    fig, ax_t = plt.subplots(figsize=(10, 6))
    lines, labels = [], []

    if recent["Ambient_Temperature_C_Smoothed"].notna().any():
        line = ax_t.plot(
            recent["Timestamp"], recent["Ambient_Temperature_C_Smoothed"],
            color=COLORS["red"], label="Ambient temperature",
        )
        lines += line
        labels += [item.get_label() for item in line]
    ax_t.set_ylabel("Temperature (°C)")
    ax_t.grid(alpha=0.3)

    if recent["Ambient_Humidity_percent_Smoothed"].notna().any():
        ax_h = ax_t.twinx()
        line = ax_h.plot(
            recent["Timestamp"], recent["Ambient_Humidity_percent_Smoothed"],
            color=COLORS["cyan"], label="Ambient humidity", alpha=0.85,
        )
        lines += line
        labels += [item.get_label() for item in line]
        ax_h.set_ylabel("Relative humidity (%)")
        ax_h.set_ylim(0, 100)

    if lines:
        ax_t.legend(lines, labels, loc="best")
    else:
        ax_t.text(
            0.5, 0.5, "No recent temperature/humidity data",
            transform=ax_t.transAxes, ha="center", va="center",
        )

    ax_t.xaxis.set_major_formatter(
        mdates.DateFormatter("%m-%d\n%H:%M", tz=LOCAL_TZ)
    )
    ax_t.tick_params(axis="x", rotation=30)
    add_figure_header(fig, "TEMPESTAS SUMMARY  |  LATEST 24 HOURS")
    fig.tight_layout(rect=(0, 0, 1, 0.945), pad=0.7)
    tmp = f"{output_path}.tmp.png"
    fig.savefig(tmp, dpi=120)
    plt.close(fig)
    os.replace(tmp, output_path)


def generate_forecast_diagnostics(data, predict_data):
    """Write the TCN loss history and a five-hours-back/five-hours-forward plot."""
    if os.path.exists(FORECAST_REPORT_FILE):
        try:
            with open(FORECAST_REPORT_FILE, encoding="utf-8") as f:
                report = json.load(f)
            history = pd.DataFrame(report.get("tcn_loss_history", []))
            if not history.empty:
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.plot(history["epoch"], history["training_loss"], label="Training", color=COLORS["cyan"])
                ax.plot(history["epoch"], history["validation_loss"], label="Validation", color=COLORS["amber"])
                ax.set_xlabel("Epoch")
                ax.set_ylabel("Scaled Huber loss")
                add_figure_header(
                    fig,
                    f"TCN LEARNING CURVE  |  SELECTED MODEL: {str(report.get('selected_model', 'unknown')).upper()}",
                )
                ax.grid(alpha=0.3); ax.legend()
                fig.tight_layout(rect=(0, 0, 1, 0.945), pad=0.7)
                tmp = f"{FORECAST_LOSS_PLOT}.tmp.png"
                fig.savefig(tmp, dpi=120); plt.close(fig); os.replace(tmp, FORECAST_LOSS_PLOT)
        except Exception as exc:
            logging.warning("Forecast loss plot failed: %s", exc)

    forecast = _prepare_prediction_overlay(predict_data, data["Timestamp"].max())
    if data.empty or forecast.empty:
        return
    latest = data["Timestamp"].max()
    observed = data[data["Timestamp"] >= latest - pd.Timedelta(hours=5)]
    model_name = str(forecast["Model"].iloc[0]) if "Model" in forecast else ""
    model_color = MODEL_COLORS.get(model_name, COLORS["magenta"])
    fig, (temp_ax, humidity_ax) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    temp_ax.plot(observed["Timestamp"], observed["Ambient_Temperature_C_Smoothed"], color=COLORS["cyan"], label="Observed")
    temp_ax.plot(forecast["Timestamp"], forecast["Predicted_Temperature_C"], linestyle="--", color=model_color, label=f"{model_name or 'Model'} forecast")
    temp_ax.fill_between(forecast["Timestamp"], forecast["Temperature_Lower_C"], forecast["Temperature_Upper_C"], color=model_color, alpha=0.15, label="80% interval")
    temp_ax.axvline(latest, color=COLORS["muted"], linestyle=":", label="Forecast issued")
    temp_ax.set_ylabel("°C"); _add_fahrenheit_axis(temp_ax); temp_ax.legend(loc="best"); temp_ax.grid(alpha=0.3)
    temp_ax.set_title("Temperature: Five Hours Observed + Five Hours Forecast")

    humidity_ax.plot(observed["Timestamp"], observed["Ambient_Humidity_percent_Smoothed"], color=COLORS["cyan"], label="Observed")
    humidity_ax.plot(forecast["Timestamp"], forecast["Predicted_Humidity_percent"], linestyle="--", color=model_color, label=f"{model_name or 'Model'} forecast")
    humidity_ax.fill_between(forecast["Timestamp"], forecast["Humidity_Lower_percent"], forecast["Humidity_Upper_percent"], color=model_color, alpha=0.15, label="80% interval")
    humidity_ax.axvline(latest, color=COLORS["muted"], linestyle=":", label="Forecast issued")
    humidity_ax.set_ylabel("% RH"); humidity_ax.set_ylim(0, 100); humidity_ax.legend(loc="best"); humidity_ax.grid(alpha=0.3)
    humidity_ax.set_title("Relative Humidity: Five Hours Observed + Five Hours Forecast")
    humidity_ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M", tz=LOCAL_TZ))
    humidity_ax.tick_params(axis="x", rotation=30)
    add_figure_header(fig, "FORECAST DIAGNOSTIC  |  5 HOURS OBSERVED + 5 HOURS FORECAST")
    fig.tight_layout(rect=(0, 0, 1, 0.945), pad=0.7)
    tmp = f"{FORECAST_DIAGNOSTIC_PLOT}.tmp.png"
    fig.savefig(tmp, dpi=120); plt.close(fig); os.replace(tmp, FORECAST_DIAGNOSTIC_PLOT)


def save_last_minute_averages(data, predict_data, output_file, flags):
    if data.empty:
        return
    latest = data["Timestamp"].max()
    recent = data[data["Timestamp"] >= latest - pd.Timedelta(minutes=1)]
    if recent.empty:
        recent = data.tail(1)

    temp_c = pd.to_numeric(
        recent["Ambient_Temperature_C"], errors="coerce"
    ).mean()
    temp_f = temp_c * 9 / 5 + 32 if np.isfinite(temp_c) else np.nan
    humidity = pd.to_numeric(
        recent["Ambient_Humidity_percent"], errors="coerce"
    ).mean()
    pressure = pd.to_numeric(recent["Secondary_Pressure_hPa"], errors="coerce").mean()
    lux = (
        recent["Camera_Lux_Recent"].mean()
        if recent["Camera_Lux_Recent"].notna().any()
        else np.nan
    )
    if "BME280_Pressure_hPa" in recent and pd.to_numeric(
        recent["BME280_Pressure_hPa"], errors="coerce"
    ).notna().any():
        secondary_model = "BME280"
    elif "BME680_Pressure_hPa" in recent and pd.to_numeric(
        recent["BME680_Pressure_hPa"], errors="coerce"
    ).notna().any():
        secondary_model = "BME680 (historical hardware)"
    else:
        secondary_model = "Unavailable"

    forecast = _prepare_prediction_overlay(predict_data, latest)
    local_time = latest.tz_convert(LOCAL_TZ)

    current_rows = [
        ("Updated", local_time.strftime("%Y-%m-%d %H:%M:%S %Z")),
        ("Environmental sensor", secondary_model),
        (
            "Temperature",
            f"{temp_c:.2f} °C / {temp_f:.2f} °F"
            if np.isfinite(temp_c) else "Unavailable",
        ),
        (
            "Humidity",
            f"{humidity:.1f} %" if np.isfinite(humidity) else "Unavailable",
        ),
        (
            "Pressure",
            f"{pressure:.2f} hPa" if np.isfinite(pressure) else "Unavailable",
        ),
        (
            "Camera light",
            f"{lux:.1f} lx" if np.isfinite(lux) else "Unavailable",
        ),
    ]
    current_table_rows = "\n".join(
        f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in current_rows
    )

    summary_horizons = (10, 60, 180, 300)
    forecast_rows = []
    if not forecast.empty and "Horizon_Minutes" in forecast:
        horizons = pd.to_numeric(forecast["Horizon_Minutes"], errors="coerce")
        for minutes in summary_horizons:
            matching = forecast[horizons == minutes]
            if matching.empty:
                continue
            row = matching.iloc[0]
            forecast_time = pd.to_datetime(row["Timestamp"], utc=True).tz_convert(LOCAL_TZ)
            label = forecast_time.strftime("%I:%M %p %Z").lstrip("0")
            predicted_c = float(row["Predicted_Temperature_C"])
            predicted_f = predicted_c * 9.0 / 5.0 + 32.0
            predicted_rh = float(row["Predicted_Humidity_percent"])
            forecast_rows.append(
                f"<tr><th>{label}</th><td>{predicted_c:.1f} °C / "
                f"{predicted_f:.1f} °F</td><td>{predicted_rh:.0f} %</td></tr>"
            )
    forecast_table_rows = "\n".join(forecast_rows) or (
        '<tr><td colspan="3">Forecast not yet available</td></tr>'
    )
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Weather Summary</title>
<style>
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid black; padding: 8px; text-align: center; }}
.forecast-heading {{ margin: 14px 0 5px; font-size: 13pt; color: #2a4e1a; }}
.forecast-table th:first-child {{ width: 28%; }}
</style>
</head>
<body data-observation-timestamp="{latest.isoformat()}">
<table>
{current_table_rows}
</table>
<h2 class="forecast-heading">Local Forecast</h2>
<table class="forecast-table">
<thead><tr><th>Forecast Time</th><th>Temperature</th><th>Relative Humidity</th></tr></thead>
<tbody>
{forecast_table_rows}
</tbody>
</table>
</body>
</html>
"""
    _safe_atomic_text_write(output_file, html)


_CAMERA_IMAGE_NAME = re.compile(r"\d{8}_\d{6}\.jpg")


def _camera_images(image_dir):
    """Paths of the camera images in order of the UTC capture time in their names.

    Uses names only: a stat() of every image costs several seconds per pass on
    the NTFS data disk.
    """
    try:
        names = os.listdir(image_dir)
    except FileNotFoundError:
        return []
    return [os.path.join(image_dir, name)
            for name in sorted(names) if _CAMERA_IMAGE_NAME.fullmatch(name)]


def _newest_camera_image(image_dir):
    """Newest camera image, ignoring names over a day ahead (wrong Pi clock)."""
    limit = time.strftime("%Y%m%d_%H%M%S.jpg", time.gmtime(time.time() + 86400))
    for path in reversed(_camera_images(image_dir)):
        if os.path.basename(path) <= limit:
            return path
    return None


def save_latest_copy(
    image_dir,
    output_name="latest.jpg",
    thumbnail_name="latest_thumbnail.jpg",
):
    latest_file = _newest_camera_image(image_dir)
    if latest_file is None:
        return False
    tmp = os.path.join(image_dir, f".{output_name}.tmp")
    shutil.copy2(latest_file, tmp)
    os.replace(tmp, os.path.join(image_dir, output_name))

    thumbnail_path = os.path.join(image_dir, thumbnail_name)
    thumbnail_tmp = os.path.join(image_dir, f".{thumbnail_name}.tmp")
    with Image.open(latest_file) as source:
        thumbnail = source.convert("RGB")
        thumbnail.thumbnail((960, 720), Image.Resampling.LANCZOS)
        thumbnail.save(thumbnail_tmp, format="JPEG", quality=78, optimize=True)
    os.replace(thumbnail_tmp, thumbnail_path)
    # Keep generated derivatives older than their source. This prevents an
    # already-running watchdog from mistaking the thumbnail for a new camera
    # capture during a rolling deployment.
    source_stat = os.stat(latest_file)
    os.utime(
        thumbnail_path,
        ns=(source_stat.st_atime_ns, max(0, source_stat.st_mtime_ns - 1)),
    )
    return True


PREVIEW_KEEP_NEWEST = 7_200   # about a month; older gallery pages show the full images
PREVIEW_MAX_PER_RUN = 40


def update_gallery_previews(image_dir, preview_dir, newest=PREVIEW_KEEP_NEWEST, limit=PREVIEW_MAX_PER_RUN):
    """Make small copies of the newest camera images for image_viewer.html.

    Works from the newest image backwards, at most ``limit`` per call, so an
    empty folder fills up over many runs without a long run. Returns the
    number of previews made.
    """
    os.makedirs(preview_dir, exist_ok=True)
    existing = set(os.listdir(preview_dir))
    missing = [path for path in reversed(_camera_images(image_dir)[-newest:])
               if os.path.basename(path) not in existing]
    made = 0
    for path in missing[:limit]:
        name = os.path.basename(path)
        temporary = os.path.join(preview_dir, f".{name}.tmp")
        try:
            with Image.open(path) as source:
                source.draft("RGB", (1280, 960))  # decode at reduced size: several times faster
                preview = source.convert("RGB")
                preview.thumbnail((640, 480), Image.Resampling.LANCZOS)
                preview.save(temporary, format="JPEG", quality=78, optimize=True)
            os.replace(temporary, os.path.join(preview_dir, name))
            made += 1
        except Exception as exc:  # the gallery then shows the full image
            logging.info("No gallery preview for %s: %s", name, exc)
    return made


def _parse_image_timestamp(path):
    name = os.path.splitext(os.path.basename(path))[0]
    try:
        # Pi currently names images using its UTC system clock.
        return pd.Timestamp(datetime.strptime(name, "%Y%m%d_%H%M%S"), tz="UTC")
    except ValueError:
        return None


def _font(size):
    for candidate in ["DejaVuSans.ttf", "arial.ttf"]:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _latest_source_image_mtime(image_dir):
    latest_file = _newest_camera_image(image_dir)
    return None if latest_file is None else os.path.getmtime(latest_file)


def _video_needs_update(image_dir, output_video, minimum_age=None):
    latest_source = _latest_source_image_mtime(image_dir)
    if latest_source is None:
        return False
    if not os.path.exists(output_video):
        return True
    if latest_source <= os.path.getmtime(output_video):
        return False
    if minimum_age is not None and time.time() - os.path.getmtime(output_video) < minimum_age:
        return False
    return True


def _generate_webm_with_plot(image_dir, output_video, data, lookback, fps):
    now = pd.Timestamp.now(tz="UTC")
    start = now - pd.Timedelta(lookback)
    images = []
    first_name = start.strftime("%Y%m%d_%H%M%S.jpg")
    for path in _camera_images(image_dir):
        if os.path.basename(path) < first_name:
            continue
        ts = _parse_image_timestamp(path)
        if ts is not None and start <= ts <= now:
            images.append((path, ts))
    images.sort(key=lambda item: item[1])
    if len(images) < 2:
        logging.info("Not enough recent images for %s", output_video)
        return
    data_window = data[(data["Timestamp"] >= start) & (data["Timestamp"] <= now)]
    if len(data_window) > 1000:
        data_window = data_window.iloc[:: max(1, len(data_window) // 1000)]

    def frames():
        for img_path, ts in images:
            try:
                with Image.open(img_path) as source:
                    img = source.convert("RGB")
                    img.thumbnail((1280, 960), Image.Resampling.LANCZOS)
                    camera_frame = Image.new("RGB", (1280, 960), "black")
                    camera_frame.paste(img, ((1280 - img.width) // 2, (960 - img.height) // 2))
            except Exception as exc:
                logging.warning("Skipping unreadable image %s: %s", img_path, exc)
                continue

            local_ts = ts.tz_convert(LOCAL_TZ)
            draw = ImageDraw.Draw(camera_frame)
            text = local_ts.strftime("%Y-%m-%d %H:%M:%S %Z")
            draw.rectangle((5, 5, 525, 45), fill=(0, 0, 0))
            draw.text((12, 10), text, font=_font(24), fill=(255, 255, 255))

            subset = data_window[data_window["Timestamp"] <= ts]
            fig, ax = plt.subplots(figsize=(12.8, 3.2), dpi=100)
            plotted = False
            if not subset.empty and subset["Ambient_Temperature_C_Smoothed"].notna().any():
                ax.plot(subset["Timestamp"], subset["Ambient_Temperature_C_Smoothed"], label="Temperature")
                ax.set_ylabel("°C"); plotted = True
            if not subset.empty and subset["Ambient_Humidity_percent_Smoothed"].notna().any():
                ax2 = ax.twinx()
                ax2.plot(subset["Timestamp"], subset["Ambient_Humidity_percent_Smoothed"], alpha=0.6, label="RH")
                ax2.set_ylabel("% RH"); ax2.set_ylim(0, 100); plotted = True
            if not plotted:
                ax.text(0.5, 0.5, "No weather data", transform=ax.transAxes, ha="center", va="center")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=LOCAL_TZ))
            ax.grid(alpha=0.3); fig.tight_layout()
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            plot_img = Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")
            plt.close(fig)

            combined = Image.new("RGB", (1280, 1280))
            combined.paste(camera_frame, (0, 0))
            combined.paste(plot_img, (0, 960))
            yield combined

    count = _stream_webm_frames(frames(), output_video, (1280, 1280), fps)
    logging.info("Wrote %s with %d streamed frames", output_video, count)


def generate_hourly_video_with_plot(image_dir, output_video, data, sensor_flags=None):
    if _video_needs_update(image_dir, output_video):
        _generate_webm_with_plot(image_dir, output_video, data, "1h", 1000 / 150)


def generate_daily_video_with_plot(image_dir, output_video, data, sensor_flags=None):
    if _video_needs_update(image_dir, output_video, minimum_age=3600):
        _generate_webm_with_plot(image_dir, output_video, data, "24h", 4)


def gather_system_stats(output_file=None):
    output_file = output_file or SERVER_STATS_FILE
    cpu_usage = psutil.cpu_percent(interval=1)
    memory_pct = psutil.virtual_memory().percent
    try:
        temps = psutil.sensors_temperatures()
        cpu_temp = temps.get("coretemp", [])[0].current if temps.get("coretemp") else np.nan
    except Exception:
        cpu_temp = np.nan
    write_header = not os.path.exists(output_file) or os.path.getsize(output_file) == 0
    with open(output_file, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["Timestamp", "CPU_Usage_pct", "Memory_Usage_pct", "CPU_Temp_C"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            round(cpu_usage, 1),
            round(memory_pct, 1),
            round(cpu_temp, 1) if np.isfinite(cpu_temp) else "",
        ])


def plot_system_stats(csv_file=None, output_image=None):
    csv_file = csv_file or SERVER_STATS_FILE
    output_image = output_image or os.path.join(BASE_DIR, "system_stats_plot.png")
    if not os.path.exists(csv_file):
        return
    df = pd.read_csv(csv_file)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce", utc=True)
    df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp").tail(2000)
    if df.empty:
        return
    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax1.plot(df["Timestamp"], pd.to_numeric(df["CPU_Usage_pct"], errors="coerce"), label="CPU usage")
    ax1.plot(df["Timestamp"], pd.to_numeric(df["Memory_Usage_pct"], errors="coerce"), label="Memory usage")
    ax1.set_ylabel("Usage (%)")
    ax1.set_ylim(0, 100)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left")
    if "CPU_Temp_C" in df.columns:
        ax2 = ax1.twinx()
        ax2.plot(df["Timestamp"], pd.to_numeric(df["CPU_Temp_C"], errors="coerce"), alpha=0.7, label="CPU temp")
        ax2.set_ylabel("CPU temperature (°C)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M", tz=LOCAL_TZ))
    ax1.tick_params(axis="x", rotation=30)
    add_figure_header(fig, "CIRRUS SYSTEM STATISTICS")
    fig.tight_layout(rect=(0, 0, 1, 0.945), pad=0.7)
    tmp = f"{output_image}.tmp.png"
    fig.savefig(tmp, dpi=120)
    plt.close(fig)
    os.replace(tmp, output_image)


def plot_pi_system_stats(csv_file=None, output_image=None):
    csv_file = csv_file or PI_SYSTEM_FILE
    output_image = output_image or os.path.join(BASE_DIR, "pi_system_stats_plot.png")
    if not os.path.exists(csv_file):
        return
    df = pd.read_csv(csv_file)
    required = {"Timestamp", "CPU_Temperature_C", "CPU_Usage_percent", "Memory_Usage_percent"}
    if not required.issubset(df.columns):
        return
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce", utc=True)
    df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp").tail(20000)
    if df.empty:
        return
    cpu_color = COLORS["cyan"]
    memory_color = COLORS["green"]
    temp_color = COLORS["red"]
    disk_color = COLORS["violet"]

    fig, usage_ax = plt.subplots(figsize=(15, 6))
    cpu = pd.to_numeric(df["CPU_Usage_percent"], errors="coerce")
    memory = pd.to_numeric(df["Memory_Usage_percent"], errors="coerce")
    usage_ax.plot(df["Timestamp"], cpu, color=cpu_color, linewidth=1.2, label="CPU usage")
    usage_ax.plot(df["Timestamp"], memory, color=memory_color, linewidth=1.6, label="Memory usage")
    usage_ax.set_ylim(0, 100)
    usage_ax.set_ylabel("CPU / memory usage (%)", color=cpu_color)
    usage_ax.tick_params(axis="y", colors=cpu_color)
    usage_ax.grid(alpha=0.25)

    temp_ax = usage_ax.twinx()
    cpu_temp = pd.to_numeric(df["CPU_Temperature_C"], errors="coerce")
    temp_ax.plot(
        df["Timestamp"], cpu_temp, color=temp_color, linewidth=1.5,
        alpha=0.85, label="CPU temperature",
    )
    temp_ax.set_ylabel("CPU temperature (°C)", color=temp_color)
    temp_ax.tick_params(axis="y", colors=temp_color)

    # A second, outward-offset right axis keeps disk capacity in its native GB
    # without flattening the percentage and temperature series.
    if "Disk_Free_GB" in df.columns:
        disk = pd.to_numeric(df["Disk_Free_GB"], errors="coerce")
        if disk.notna().any():
            disk_ax = usage_ax.twinx()
            disk_ax.spines["right"].set_position(("outward", 62))
            disk_ax.plot(
                df["Timestamp"], disk, color=disk_color, linewidth=1.5,
                linestyle="--", label="Disk free",
            )
            disk_ax.set_ylabel("Disk free (GB)", color=disk_color)
            disk_ax.tick_params(axis="y", colors=disk_color)

    # Show any active or historical Pi under-voltage/throttling state at the
    # top edge of the percentage scale, where it remains visible at a glance.
    if "Pi_Throttled_Hex" in df.columns:
        def throttled(value):
            try:
                return int(str(value).strip(), 0) != 0
            except (TypeError, ValueError):
                return False

        throttle_mask = df["Pi_Throttled_Hex"].map(throttled)
        if throttle_mask.any():
            usage_ax.scatter(
                df.loc[throttle_mask, "Timestamp"],
                np.full(throttle_mask.sum(), 98),
                color=COLORS["amber"], marker="x", s=28, zorder=5,
                label="Throttle / under-voltage flag",
            )

    usage_ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M", tz=LOCAL_TZ))
    usage_ax.tick_params(axis="x", rotation=30)
    usage_ax.set_xlabel(f"Time ({LOCAL_TZ.key})")
    add_figure_header(fig, "RASPBERRY PI HEALTH")

    handles = []
    labels = []
    for axis in fig.axes:
        axis_handles, axis_labels = axis.get_legend_handles_labels()
        handles.extend(axis_handles)
        labels.extend(axis_labels)
    usage_ax.legend(handles, labels, loc="upper left", ncol=2, framealpha=0.9)

    fig.tight_layout(rect=(0, 0, 1, 0.945), pad=0.7)
    fig.subplots_adjust(right=0.86)
    tmp = f"{output_image}.tmp.png"
    fig.savefig(tmp, dpi=120)
    plt.close(fig)
    os.replace(tmp, output_image)


# The forecaster and forecasts of this run, kept by prepare_forecast() for
# run_shadow_forecasts().
_latest_issue = None


def run_shadow_forecasts():
    """Compare models trained on all data with the live ones (forecast_shadow.py).

    Runs after every product has been written; nothing published uses it."""
    if _latest_issue is None:
        return
    try:
        import forecast_shadow
        forecast_shadow.run(*_latest_issue, MASTER_FILE, MODEL_FILE)
    except Exception as exc:
        logging.warning("Shadow forecasts failed: %s", exc)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _load_or_train_forecaster(master_file: str):
    """(forecaster, models_ready).

    models_ready is False when the model could neither be loaded nor trained;
    the forecaster can then issue only the baselines. When even the full
    forecaster cannot be built, a baselines-only one (no training dataset) is
    tried; (None, False) when that fails too.
    """
    try:
        forecaster = WeatherForecaster(master_file=master_file, device=pick_device())
    except Exception as exc:
        if isinstance(exc, InsufficientForecastData):
            logging.info("Forecast unavailable: %s", exc)
        else:
            logging.warning("Forecast initialization failed: %s", exc)
        try:
            return WeatherForecaster(master_file=master_file, baselines_only=True), False
        except Exception as baseline_exc:
            logging.warning("No baseline forecast possible either: %s", baseline_exc)
            return None, False

    need_train = not os.path.exists(MODEL_FILE)
    if os.path.exists(MODEL_FILE):
        model_age = datetime.now(timezone.utc) - datetime.fromtimestamp(
            os.path.getmtime(MODEL_FILE), tz=timezone.utc
        )
        if model_age > timedelta(hours=6):
            need_train = True

    if not need_train:
        try:
            forecaster.load_model(MODEL_FILE)
        except Exception as exc:
            logging.warning("Existing v4 forecast model unusable; retraining: %s", exc)
            need_train = True

    if need_train:
        try:
            report = forecaster.train_and_select(epochs=40)
            forecaster.save_model(MODEL_FILE)
            logging.info(
                "Forecast model selected: %s; relative validation score %.3f; TCN trained on %s",
                report["selected_model"],
                report["validation_score_relative_to_persistence"][report["selected_model"]],
                report["training_hardware"]["device"],
            )
        except Exception as exc:
            logging.warning("Forecast training failed: %s", exc)
            return forecaster, False
    return forecaster, True


def _finite(value):
    """value as a float, or None when it is missing, not a number or not finite."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _live_ranking() -> list:
    """(model, combined skill) of the models with at least 1200 verified
    forecasts in the last 7 days, best first. Combined skill is the mean of the
    temperature and humidity MAE relative to persistence. A model whose entry
    is malformed or whose skill is not a finite number has no live score."""
    if not os.path.exists(FORECAST_METRICS_FILE):
        return []
    try:
        with open(FORECAST_METRICS_FILE, encoding="utf-8") as handle:
            live_metrics = json.load(handle)
        models = live_metrics.get("scopes", {}).get("7_days", {}).get("models", {})
        eligible = {}
        for name, values in models.items():
            if not isinstance(values, dict):
                continue
            count = _finite(values.get("count", 0))
            temp_skill = _finite(values.get("temperature_skill_vs_persistence"))
            humidity_skill = _finite(values.get("humidity_skill_vs_persistence"))
            if count is not None and count >= 1200 and temp_skill is not None and humidity_skill is not None:
                eligible[name] = (temp_skill + humidity_skill) / 2.0
        return sorted(eligible.items(), key=lambda item: item[1])
    except Exception as exc:
        logging.warning("Could not apply live model selection: %s", exc)
        return []


def _seasonal_before_persistence(skills: dict, validation: dict) -> bool:
    """Seasonal is tried before persistence unless its live combined skill, or
    without one its validation score, is at or above LIVE_SKILL_LIMIT."""
    score = skills["seasonal"] if "seasonal" in skills else _finite(validation.get("seasonal"))
    return score is None or score < LIVE_SKILL_LIMIT


def _forecast_preference(forecaster):
    """Models in order of preference for publication, and why the first is preferred.

    First: the pinned model while the pin lasts; otherwise the live 7-day
    winner (persistence if even the winner's combined skill is not below
    LIVE_SKILL_LIMIT) once at least 1200 forecasts per model have been
    verified, and before that the validation winner of the last training.
    Then the learned models whose live combined skill is below the limit, best
    first; the learned models without a live score whose validation score is
    below the limit (or missing), by validation score; seasonal by the same
    rule; persistence; and last every model whose live combined skill, or
    without one its validation score, is at or above the limit: first those
    with a live score, then the others, each best first.
    """
    ranking = _live_ranking()
    skills = dict(ranking)
    validation = forecaster.report.get("validation_score_relative_to_persistence", {})
    if not isinstance(validation, dict):
        validation = {}
    scores = {name: _finite(value) for name, value in validation.items()}
    chosen = forecaster.selected_model
    chosen_score = scores.get(chosen)
    reason = "validation winner of the last training, score " + (
        f"{chosen_score:.3f}" if chosen_score is not None else "unknown")
    if ranking:
        live_winner, live_skill = ranking[0]
        chosen = live_winner if live_skill < LIVE_SKILL_LIMIT else "persistence"
        logging.info("Live verification selected %s (combined skill %.3f)", chosen, skills.get(chosen, 1.0))
        reason = (
            f"live 7-day winner, combined skill {live_skill:.3f}" if chosen == live_winner
            else f"the live 7-day winner {live_winner} has combined skill {live_skill:.3f}, "
                 f"not below {LIVE_SKILL_LIMIT}"
        )
    if _utc_now() < PINNED_FORECAST_MODEL_UNTIL:
        until = PINNED_FORECAST_MODEL_UNTIL.strftime("%Y-%m-%d %H:%M UTC")
        logging.info(
            "Forecast model pin active until %s: %s preferred; the live selection would have chosen %s (%s)",
            until, PINNED_FORECAST_MODEL, chosen, reason,
        )
        chosen, reason = PINNED_FORECAST_MODEL, f"pinned until {until}"
    learned = [name for name in FORECAST_MODELS if name not in BASELINE_MODELS]
    unscored = [name for name in learned + ["seasonal"] if name not in skills]
    by_validation = lambda name: scores.get(name) if scores.get(name) is not None else float("inf")
    order = [chosen]
    order += [name for name, skill in ranking if name in learned and skill < LIVE_SKILL_LIMIT]
    order += sorted((name for name in unscored if name in learned
                     and (scores.get(name) is None or scores[name] < LIVE_SKILL_LIMIT)), key=by_validation)
    if _seasonal_before_persistence(skills, validation):
        order.append("seasonal")
    order.append("persistence")
    order += [name for name, skill in ranking
              if name in learned + ["seasonal"] and skill >= LIVE_SKILL_LIMIT]
    order += sorted((name for name in unscored
                     if scores.get(name) is not None and scores[name] >= LIVE_SKILL_LIMIT), key=by_validation)
    return list(dict.fromkeys(order)), reason


def _complete_forecast(predictions: pd.DataFrame) -> bool:
    values = predictions[["Predicted_Temperature_C", "Predicted_Humidity_percent"]].to_numpy(dtype=float)
    return len(values) > 0 and bool(np.isfinite(values).all())


def prepare_forecast(master_file: str) -> pd.DataFrame:
    """Train/load v4 and return direct five-minute forecasts through +5h.

    The published forecast (predictions.csv) is the first model in order of
    preference (_forecast_preference) that produces a complete, plausible
    forecast for this issue. Every model that produces a plausible forecast is
    archived, and matured forecasts are verified on every run, also when no
    forecast could be issued. Without a usable model only the baselines are
    issued; they are published but not archived, because without a model
    there are no residual intervals or validation scores to archive with them.
    """
    columns = [
        "Issued_At", "Timestamp", "Horizon_Minutes", "Horizon_Hours", "Predicted_Temperature_C",
        "Temperature_Lower_C", "Temperature_Upper_C", "Predicted_Humidity_percent",
        "Humidity_Lower_percent", "Humidity_Upper_percent", "Model", "Validation_Score",
    ]
    empty = pd.DataFrame(columns=columns)
    global _latest_issue
    _latest_issue = None
    predictions, added = empty, 0
    forecaster, models_ready = _load_or_train_forecaster(master_file)
    if forecaster is not None:
        if models_ready:
            try:
                order, reason = _forecast_preference(forecaster)
            except Exception as exc:
                order = list(dict.fromkeys([forecaster.selected_model, "persistence"]))
                reason = "fallback order after an error"
                logging.warning("Could not work out the forecast model order (%s); trying %s",
                                exc, " then ".join(order))
        else:
            # Only the baselines can be issued; seasonal by the usual rule, persistence otherwise first.
            try:
                validation = forecaster.report.get("validation_score_relative_to_persistence", {})
                seasonal_first = _seasonal_before_persistence(
                    dict(_live_ranking()), validation if isinstance(validation, dict) else {})
            except Exception as exc:
                logging.warning("Could not work out the baseline order (%s); persistence first", exc)
                seasonal_first = False
            order = ["seasonal", "persistence"] if seasonal_first else ["persistence", "seasonal"]
            reason = "no usable forecast model; observations only"
        candidates = FORECAST_MODELS if models_ready else BASELINE_MODELS
        forecasts, failed = {}, {}
        for name in dict.fromkeys(tuple(candidates) + tuple(order)):
            try:
                forecasts[name] = forecaster.predict(name)
            except Exception as exc:
                # ImplausibleForecast messages already start with the model name.
                failed[name] = str(exc) if isinstance(exc, ImplausibleForecast) else f"{name}: {exc}"
        try:
            published, skipped = None, []
            for name in order:
                if name not in forecasts:
                    skipped.append(failed[name])
                elif not _complete_forecast(forecasts[name]):
                    skipped.append(f"{name}: forecast has missing values")
                else:
                    published = name
                    break
            if published is None:
                logging.warning("No forecast model produced a forecast; predictions.csv not updated: %s",
                                "; ".join(skipped))
            else:
                if skipped:
                    logging.warning("Publishing the %s forecast, next in order of preference after: %s",
                                    published, "; ".join(skipped))
                else:
                    logging.info("Publishing the %s forecast (%s)", published, reason)
                forecaster.save_predictions_to_csv(forecasts[published], PREDICT_FILE)
                predictions = forecasts[published]
                if models_ready:
                    _latest_issue = (forecaster, forecasts, published)
        except Exception as exc:
            logging.warning("Forecast inference failed: %s", exc)
        if models_ready:
            try:
                # An implausible or unavailable model is left out of this issue's
                # archive rows rather than clipped, so it is neither verified nor
                # shown on the leaderboard.
                for name in FORECAST_MODELS:
                    if name in failed:
                        logging.warning("Forecast model unavailable for this issue: %s", failed[name])
                archived = [forecasts[name] for name in FORECAST_MODELS if name in forecasts]
                training_end = forecaster.report.get("test_end")
                added = archive_candidate_forecasts(
                    archived, FORECAST_ARCHIVE_FILE, training_end=training_end,
                )
            except Exception as exc:
                logging.warning("Forecast archiving failed: %s", exc)
        else:
            logging.warning("No usable forecast model: nothing archived for this issue")
    try:
        verified = verify_matured_forecasts(
            FORECAST_ARCHIVE_FILE, master_file, FORECAST_VERIFICATION_FILE,
        )
        generate_verification_products(
            FORECAST_VERIFICATION_FILE, FORECAST_METRICS_FILE,
            FORECAST_SKILL_PLOT, FORECAST_SCATTER_PLOT,
            FORECAST_LEADERBOARD_PLOT, FORECAST_COVERAGE_PLOT,
        )
        logging.info(
            "Forecast ledger updated: archived=%d newly_verified=%d", added, verified
        )
    except Exception as exc:
        logging.warning("Forecast verification failed: %s", exc)
    return predictions


def run_wildlife_detection():
    if bird_detection is None:
        logging.warning("Bird detection unavailable: %s", _BIRD_IMPORT_ERROR)
        return
    try:
        bird_detection.run_detection_pipeline(
            image_dir=IMAGE_DIR,
            output_dir=os.path.join(IMAGE_DIR, "birds"),
            confidence_threshold=0.55,
            log_file=os.path.join(IMAGE_DIR, "birds", "processed_images.json"),
            hours_back=3,
            target_classes=[
                "animal", "bird", "deer", "squirrel", "cat", "dog", "rabbit",
                "fox", "raccoon", "opossum", "skunk", "coyote", "mouse",
                "rat", "vole", "chipmunk", "groundhog", "badger", "weasel",
                "hawk", "owl", "crow", "raven", "turkey", "woodpecker",
            ],
        )
    except Exception as exc:
        logging.warning("Bird detection failed: %s", exc)


def main():
    logging.info("Starting server weather processing")
    os.makedirs(BASE_DIR, exist_ok=True)
    os.makedirs(IMAGE_DIR, exist_ok=True)

    try:
        gather_system_stats()
    except Exception as exc:
        logging.warning("gather_system_stats failed: %s", exc)

    try:
        master_data = load_master_data(MASTER_FILE)
    except Exception as exc:
        logging.error("Cannot load weather master: %s", exc)
        return 1

    if master_data.empty:
        logging.warning("Weather master contains no rows; nothing to plot")
        return 0

    flags = check_sensor_validity(master_data)

    # Derivation is row-wise/NaN-safe. A failed sensor never stops products from
    # the remaining DHT/BME channels; BME680 gas remains historical-only.
    master_data = derive_metrics(master_data, flags)
    # all_data.json (a ~480 MB copy of all_data.csv) is no longer written; nothing
    # read it, and it was rewritten on every run (removed 2026-11-19).

    try:
        generate_storm_warning_products(master_data, BASE_DIR, LOCAL_TZ)
    except Exception as exc:
        # The outlook is an additional product. It must never prevent the
        # measured-data plots and summaries from being refreshed.
        logging.warning("Local storm outlook generation failed: %s", exc)

    try:
        generate_rain_products(master_data, BASE_DIR, LOCAL_TZ)
    except Exception as exc:
        logging.warning("Local rain evidence generation failed: %s", exc)

    if flags["combined_temp"] and flags["combined_humidity"]:
        predict_data = prepare_forecast(MASTER_FILE)
    else:
        logging.info(
            "Forecast disabled while current combined temperature/humidity is unavailable"
        )
        predict_data = pd.DataFrame(
            columns=["Timestamp", "Predicted_Temperature_C"]
        )

    now_utc = pd.Timestamp.now(tz="UTC")
    max_timestamp = master_data["Timestamp"].max()
    lag = now_utc - max_timestamp
    stale = lag > pd.Timedelta(hours=1)
    if stale:
        logging.warning("Weather stream is stale by %s", lag)

    try:
        save_latest_copy(IMAGE_DIR)
    except Exception as exc:
        logging.warning("save_latest_copy failed: %s", exc)
    try:
        update_gallery_previews(IMAGE_DIR, os.path.join(BASE_DIR, "previews"))
    except Exception as exc:
        logging.warning("update_gallery_previews failed: %s", exc)

    # Always regenerate every panel from whatever measurements are genuinely
    # available. One sensor outage is a degraded channel, not a processor crash.
    for label, delta in TIME_SPANS.items():
        subset = master_data[
            master_data["Timestamp"] >= max_timestamp - pd.Timedelta(delta)
        ].copy()
        subset = _thin_for_plot(subset)
        generate_plots(
            subset,
            predict_data,
            os.path.join(BASE_DIR, f"weather_plot_{label}.png"),
            f"Weather Data ({label.replace('_', ' ').title()})",
            int(stale),
            flags,
        )
        generate_derived_plots(
            subset,
            os.path.join(BASE_DIR, f"derived_plot_{label}.png"),
            f"Derived Weather Quantities ({label.replace('_', ' ').title()})",
            int(stale),
        )

    generate_summary_plot(
        master_data, os.path.join(BASE_DIR, "summary_plot.png"), flags
    )
    generate_forecast_diagnostics(master_data, predict_data)
    save_last_minute_averages(
        master_data,
        predict_data,
        os.path.join(BASE_DIR, "small_summary.html"),
        flags,
    )

    try:
        update_epaper(master_data, predict_data, BASE_DIR, LOCAL_TZ)
    except Exception as exc:
        logging.warning("ePaper display update failed: %s", exc)

    try:
        generate_thermodynamic_state_video(master_data, THERMODYNAMIC_VIDEO)
    except Exception as exc:
        logging.warning("Thermodynamic state-space video generation failed: %s", exc)

    try:
        generate_hourly_video_with_plot(IMAGE_DIR, HOURLY_VIDEO, master_data, flags)
        generate_daily_video_with_plot(IMAGE_DIR, DAILY_VIDEO, master_data, flags)
    except Exception as exc:
        logging.warning("Timelapse video generation failed: %s", exc)

    try:
        plot_system_stats()
        plot_pi_system_stats()
    except Exception as exc:
        logging.warning("System-stat plotting failed: %s", exc)

    run_wildlife_detection()
    run_shadow_forecasts()
    logging.info("Weather processing complete")
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
