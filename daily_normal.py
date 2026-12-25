"""What is normal at this station for the time of day.

Humidity rises and temperature falls every evening, and pressure dips every
afternoon. Scores that judge a change must first subtract the usual one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAYS = 14
MINIMUM_DAYS = 5
BIN = pd.Timedelta(minutes=10)


class DailyNormal:
    """Medians over the previous 14 days at the same time of day (UTC).

    Only days before the requested time are used, so a score computed later for
    a past moment equals the one computed then. Results are NaN with fewer than
    5 usable days.
    """

    def __init__(self, data: pd.DataFrame, columns):
        times = pd.DatetimeIndex(pd.to_datetime(data["Timestamp"], errors="coerce", utc=True))
        self._bins = {}
        for column in columns:
            if column not in data:
                continue
            values = pd.Series(pd.to_numeric(data[column], errors="coerce").to_numpy(), index=times)
            values = values[values.index.notna() & values.notna().to_numpy()]
            if not values.empty:
                self._bins[column] = values.groupby(values.index.floor(BIN)).mean()

    def _past(self, column, timestamp):
        """Values at this time of day on each of the previous days, newest first."""
        if column not in self._bins:
            return np.full(DAYS, np.nan)
        now = pd.Timestamp(timestamp).floor(BIN)
        return self._bins[column].reindex([now - pd.Timedelta(days=day) for day in range(1, DAYS + 1)]).to_numpy()

    @staticmethod
    def _median(values):
        values = values[np.isfinite(values)]
        return float(np.median(values)) if len(values) >= MINIMUM_DAYS else np.nan

    def level(self, column, timestamp) -> float:
        return self._median(self._past(column, timestamp))

    def change(self, column, timestamp, delta) -> float:
        """The usual change over the period ``delta`` that ends at this time of day."""
        timestamp = pd.Timestamp(timestamp)
        return self._median(self._past(column, timestamp) - self._past(column, timestamp - delta))
