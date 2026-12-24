"""When the normal evening loss of light must not count as a sign of bad weather."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import pandas as pd

from storm_alerts import load_station_coordinates


@lru_cache(maxsize=1)
def _coordinates():
    return load_station_coordinates(Path(__file__).resolve().parent)


def hours_to_sunset(timestamp, latitude: float, longitude: float) -> float:
    """Hours until sunset of the local solar day; negative from sunset to solar midnight.

    NOAA's approximate solar equations, good to a few minutes.
    """
    solar = pd.Timestamp(timestamp).tz_convert("UTC") + pd.Timedelta(hours=longitude / 15.0)
    g = 2.0 * math.pi * (solar.dayofyear - 0.5) / 365.0
    equation_minutes = 229.18 * (
        0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
        - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g)
    )
    declination = (
        0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g)
        - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
        - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g)
    )
    phi = math.radians(latitude)
    cosine = math.cos(math.radians(90.833)) / (math.cos(phi) * math.cos(declination)) - math.tan(phi) * math.tan(declination)
    half_day = math.degrees(math.acos(max(-1.0, min(1.0, cosine)))) / 15.0
    hour = solar.hour + solar.minute / 60.0 + solar.second / 3600.0 + equation_minutes / 60.0
    return 12.0 + half_day - hour


def evening_light(timestamp, hours: float) -> bool:
    """True from ``hours`` before sunset until solar midnight.

    Without configured coordinates the light is always scored, as before.
    """
    coordinates = _coordinates()
    return coordinates is not None and hours_to_sunset(timestamp, *coordinates) <= hours
