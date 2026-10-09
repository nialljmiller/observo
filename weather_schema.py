#!/usr/bin/env python3
"""Weather CSV schemas and cross-hardware normalization helpers."""

import re

import pandas as pd

WEATHER_COMMON_PREFIX = [
    "Timestamp",
    "Ambient_Temperature_C",
    "Ambient_Humidity_percent",
    "Combined_Temperature_C",
    "Combined_Humidity_percent",
    "DHT22_Temperature_C",
    "DHT22_Humidity_percent",
]

BME280_COLUMNS = [
    "BME280_Temperature_C",
    "BME280_Humidity_percent",
    "BME280_Pressure_hPa",
    "BME280_Altitude_m",
]

BME680_COLUMNS = [
    "BME680_Temperature_C",
    "BME680_Humidity_percent",
    "BME680_Pressure_hPa",
    "BME680_Gas_Resistance_ohm",
    "BME680_Altitude_m",
]

WEATHER_COMMON_SUFFIX = [
    "Camera_Lux",
    "Camera_Lux_Age_s",
]

# The master-file superset retains the true column names from both hardware
# eras. Incoming Pi files contain exactly one BME family, not this entire list.
WEATHER_COLUMNS = (
    WEATHER_COMMON_PREFIX + BME280_COLUMNS + BME680_COLUMNS + WEATHER_COMMON_SUFFIX
)

WEATHER_NUMERIC_COLUMNS = [
    column for column in WEATHER_COLUMNS if column != "Timestamp"
]

DHT_DETAIL_RE = re.compile(
    r"^DHT22_(?P<index>[1-9]\d*)_(?P<field>GPIO|Temperature_C|Humidity_percent)$"
)
DHT_DETAIL_FIELDS = ("GPIO", "Temperature_C", "Humidity_percent")


def dht_detail_columns(columns) -> list[str]:
    """Return validated per-DHT columns in stable numeric-slot order.

    A slot is accepted only when its GPIO, temperature and humidity fields are
    all present.  Slot numbers are storage locations, not sensor identities;
    callers must use the GPIO value when labelling or comparing sensors.
    """
    found: dict[int, set[str]] = {}
    for column in columns:
        match = DHT_DETAIL_RE.fullmatch(str(column))
        if match:
            found.setdefault(int(match.group("index")), set()).add(match.group("field"))
    incomplete = {
        index: sorted(set(DHT_DETAIL_FIELDS) - fields)
        for index, fields in found.items()
        if fields != set(DHT_DETAIL_FIELDS)
    }
    if incomplete:
        raise ValueError(f"Incomplete DHT detail column group(s): {incomplete}")
    return [
        f"DHT22_{index}_{field}"
        for index in sorted(found)
        for field in DHT_DETAIL_FIELDS
    ]


def canonical_weather_columns(columns=()) -> list[str]:
    """Canonical master order for the hardware families present in ``columns``."""
    details = dht_detail_columns(columns)
    supplied = set(columns)
    secondary = []
    if supplied.intersection(BME280_COLUMNS):
        secondary.extend(BME280_COLUMNS)
    if supplied.intersection(BME680_COLUMNS):
        secondary.extend(BME680_COLUMNS)
    if len(columns) == 0:
        secondary.extend(BME280_COLUMNS)
    return WEATHER_COMMON_PREFIX + details + secondary + WEATHER_COMMON_SUFFIX


def validate_weather_columns(columns) -> list[str]:
    """Validate an incoming old-BME680 or current-BME280 Pi weather header."""
    actual = list(columns)
    details = dht_detail_columns(actual)
    supplied = set(actual)
    missing_common = [
        c for c in WEATHER_COMMON_PREFIX + WEATHER_COMMON_SUFFIX if c not in supplied
    ]
    if missing_common:
        raise ValueError(f"Missing required weather column(s): {missing_common}")
    has_280 = any(c in supplied for c in BME280_COLUMNS)
    has_680 = any(c in supplied for c in BME680_COLUMNS)
    if has_280 == has_680:
        raise ValueError("Weather file must contain exactly one complete BME280 or BME680 column family")
    family = BME280_COLUMNS if has_280 else BME680_COLUMNS
    missing_family = [c for c in family if c not in supplied]
    if missing_family:
        raise ValueError(f"Incomplete environmental-sensor column family: {missing_family}")
    expected = WEATHER_COMMON_PREFIX + details + family + WEATHER_COMMON_SUFFIX
    unexpected = [c for c in actual if c not in expected]
    if unexpected:
        raise ValueError(f"Unexpected weather column(s): {unexpected}")
    return expected


def weather_numeric_columns(columns) -> list[str]:
    return [column for column in canonical_weather_columns(columns) if column != "Timestamp"]

SYSTEM_COLUMNS = [
    "Timestamp",
    "CPU_Temperature_C",
    "CPU_Usage_percent",
    "Memory_Usage_percent",
    "Disk_Free_GB",
    "Pi_Throttled_Hex",
]

SYSTEM_NUMERIC_COLUMNS = [
    "CPU_Temperature_C",
    "CPU_Usage_percent",
    "Memory_Usage_percent",
    "Disk_Free_GB",
]

# Diagnostic ranges only. Out-of-range values are warned about but retained so
# unusual conditions or a failing sensor are visible rather than silently lost.
PLAUSIBILITY_RANGES = {
    "Ambient_Temperature_C": (-60.0, 85.0),
    "Ambient_Humidity_percent": (0.0, 100.0),
    "Combined_Temperature_C": (-60.0, 85.0),
    "Combined_Humidity_percent": (0.0, 100.0),
    "DHT22_Temperature_C": (-40.0, 80.0),
    "DHT22_Humidity_percent": (0.0, 100.0),
    "BME280_Temperature_C": (-40.0, 85.0),
    "BME280_Humidity_percent": (0.0, 100.0),
    "BME280_Pressure_hPa": (300.0, 1100.0),
    "BME280_Altitude_m": (-1000.0, 10000.0),
    "BME680_Temperature_C": (-40.0, 85.0),
    "BME680_Humidity_percent": (0.0, 100.0),
    "BME680_Pressure_hPa": (300.0, 1100.0),
    "BME680_Gas_Resistance_ohm": (1.0, 100_000_000.0),
    "BME680_Altitude_m": (-1000.0, 10000.0),
    "Camera_Lux": (0.0, 1.0e7),
    "Camera_Lux_Age_s": (0.0, 86400.0),
    "CPU_Temperature_C": (-20.0, 100.0),
    "CPU_Usage_percent": (0.0, 100.0),
    "Memory_Usage_percent": (0.0, 100.0),
    "Disk_Free_GB": (0.0, 1.0e7),
}


def plausibility_range(column: str):
    """Return a diagnostic range for fixed or dynamically numbered fields."""
    if column in PLAUSIBILITY_RANGES:
        return PLAUSIBILITY_RANGES[column]
    match = DHT_DETAIL_RE.fullmatch(column)
    if not match:
        return None
    return {
        "GPIO": (0.0, 27.0),
        "Temperature_C": (-40.0, 80.0),
        "Humidity_percent": (0.0, 100.0),
    }[match.group("field")]


def repair_combined_sensor_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Rebuild combined temperature/humidity with one-sensor fallback."""
    frame = frame.copy()
    frame = normalize_environmental_sensor_columns(frame)
    pairs = {
        "Combined_Temperature_C": ("DHT22_Temperature_C", "Secondary_Temperature_C"),
        "Combined_Humidity_percent": ("DHT22_Humidity_percent", "Secondary_Humidity_percent"),
    }
    for combined, sources in pairs.items():
        available = [column for column in sources if column in frame.columns]
        if not available:
            continue
        values = frame[available].apply(pd.to_numeric, errors="coerce")
        frame[combined] = values.mean(axis=1, skipna=True)
    return frame


def normalize_environmental_sensor_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add generic secondary-sensor values without altering source columns.

    New BME280 measurements are authoritative where present. Historical BME680
    values fill older rows. Gas deliberately has no generic replacement.
    """
    frame = frame.copy()
    fields = {
        "Temperature_C": ("BME280_Temperature_C", "BME680_Temperature_C"),
        "Humidity_percent": ("BME280_Humidity_percent", "BME680_Humidity_percent"),
        "Pressure_hPa": ("BME280_Pressure_hPa", "BME680_Pressure_hPa"),
        "Altitude_m": ("BME280_Altitude_m", "BME680_Altitude_m"),
    }
    for suffix, source_columns in fields.items():
        values = pd.Series(float("nan"), index=frame.index, dtype=float)
        for source in reversed(source_columns):
            if source in frame:
                candidate = pd.to_numeric(frame[source], errors="coerce")
                values = values.where(candidate.isna(), candidate)
        frame[f"Secondary_{suffix}"] = values
    return frame
