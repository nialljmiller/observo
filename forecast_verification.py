#!/usr/bin/env python3
"""Point-in-time forecast archiving, delayed verification, and skill reporting.

On-disk ledgers
---------------
forecast_history.csv (archive) and forecast_verification.csv (verified
forecasts) are only ever appended to; complete rows are never rewritten.

Archive: the newest issue can still be issued again (the forecaster saw the
same last five-minute bucket as the previous run); the newest values must win,
as the former drop_duplicates(keep="last") did. That issue is therefore kept in
the small sidecar forecast_history.pending.csv (about 300 rows), which is
replaced atomically on every run. When a newer issue arrives, the pending
issue is final: its rows are appended to forecast_history.csv (only rows not
already there, so an interrupted run is completed without duplicates) and then
the sidecar is replaced with the new issue. forecast_history.csv plus the
sidecar together hold exactly the rows the former full rewrite kept, in the
same order. Anomalies (an issue time older than the newest one, a missing key,
an unexpected header, an unsorted tail, archive and sidecar disagreeing) fall
back to the former full read-merge-rewrite, written atomically.

Verification ledger: a forecast is verified once, in the first run in which a
matching observation exists; Verified_At is the newest observation time of
that run and normally does not decrease from one appended row to the next.
Pending rows are archived rows (including the sidecar) whose key is not in the
ledger, among targets later than the Verified_At of a batch at least 30
minutes older than the newest one; only that end of the ledger is read. When
that end is inconsistent (Verified_At malformed, out of order, or later than
the newest observation), the run compares keys with the whole ledger and
ignores Verified_At values later than the newest observation. If all_data.csv
was rolled back behind the ledger (ignored rows whose Observed_At is also
missing from it), rows verified meanwhile get the ledger watermark as
Verified_At instead of the newest observation, so that Verified_At stays
non-decreasing; for those rows Verified_At means "ledger watermark at
verification". Rows that did not
match yet are retried while they are inside that window, like the former code
retried them on every run, and rows lost by an interrupted append are found
again. The former code re-matched every row on every run; with observations
arriving in time order this gives the same values, except that it reset
Verified_At of every row to the newest observation time.

Generating the products reads the whole ledger only when its cache is missing,
does not match, or is a day old; see "Product cache" below.

Every write is flushed and fsynced. A partial last line left by an
interrupted write is cut off before the next write; a whole row that only
lacks its newline gets it; readers ignore an unterminated last line.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import textwrap
import zlib
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd

from plot_theme import COLORS, MODEL_COLORS, add_figure_header, apply_weather_plot_theme
from weather_schema import repair_combined_sensor_values

apply_weather_plot_theme()

LOG = logging.getLogger(__name__)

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

KEYS = ["Issued_At", "Timestamp", "Model"]
# Ledger columns that generate_verification_products() uses.
PRODUCT_COLUMNS = KEYS + [
    "Horizon_Minutes", "Predicted_Temperature_C", "Predicted_Humidity_percent",
    "Actual_Temperature_C", "Actual_Humidity_percent",
    "Temperature_Error_C", "Temperature_Absolute_Error_C", "Temperature_Squared_Error_C2",
    "Humidity_Error_percent", "Humidity_Absolute_Error_percent", "Humidity_Squared_Error_percent2",
    "Temperature_Interval_Hit", "Humidity_Interval_Hit",
]
TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
# Archive rows issued earlier than (newest Verified_At - VERIFY_LOOKBACK) are
# not read by verify_matured_forecasts. Forecast horizons must stay shorter
# than this; a longer horizon in the rows read triggers a full archive read.
VERIFY_LOOKBACK = pd.Timedelta(hours=12)
# Unverified forecasts are retried while their target is later than the
# Verified_At of a ledger batch at least this much older than the newest one.
RETRY_WINDOW = pd.Timedelta(minutes=30)
_TIMESTAMP = re.compile(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}Z")
_CHUNK = 1 << 20
# Set when the archive needed a full rewrite (for example an issue older than
# the newest one): the next verification then compares keys with the whole
# ledger, because such rows can have targets outside the retry window.
_full_key_check = False


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, index=False)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp, path)


def _atomic_json(value, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp, path)


def _format_times(frame: pd.DataFrame, columns) -> None:
    for column in columns:
        frame[column] = pd.to_datetime(frame[column], errors="coerce", utc=True).dt.strftime(TIME_FORMAT)


# --------------------------------------------------------------------------
# Line-level file helpers
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class _Layout:
    has_header: bool   # False: file missing or empty
    rows_start: int    # byte offset of the first data row
    end: int           # byte offset just after the last complete line


class _Fallback(Exception):
    """The incremental archive update cannot be applied safely."""


def _header(columns) -> bytes:
    return (",".join(columns) + "\n").encode()


def _key(line: bytes) -> tuple:
    """(Issued_At, Timestamp, Model) of a CSV row; Model is the fourth column."""
    fields = line.split(b",", 4)
    return fields[0].decode(), fields[1].decode(), fields[3].decode()


def _complete_end(handle, size: int) -> int:
    """Offset just after the last newline (0 when there is none)."""
    pos = size
    while pos > 0:
        start = max(0, pos - _CHUNK)
        handle.seek(start)
        found = handle.read(pos - start).rfind(b"\n")
        if found >= 0:
            return start + found + 1
        pos = start
    return 0


def _ledger_layout(path: Path, columns) -> _Layout | None:
    """Describe a ledger file; None when its header is not the expected one."""
    expected = _header(columns)
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return _Layout(False, 0, 0)
    if size == 0:
        return _Layout(False, 0, 0)
    with path.open("rb") as handle:
        if handle.readline(len(expected) + 1) != expected:
            return None
        end = _complete_end(handle, size)
    return _Layout(True, len(expected), max(end, len(expected)))


def _fsync_write(path: Path, data: bytes, mode: str) -> None:
    with path.open(mode) as handle:
        handle.write(data)
        handle.flush(); os.fsync(handle.fileno())


def _append_bytes(path: Path, data: bytes) -> None:
    """Append complete lines (O_APPEND), then flush and fsync."""
    _fsync_write(path, data, "ab")


def _atomic_bytes(path: Path, data: bytes) -> None:
    """Replace ``path`` atomically: temporary file in the same directory, fsync, rename."""
    tmp = path.with_name(f".{path.name}.tmp")
    _fsync_write(tmp, data, "wb")
    os.replace(tmp, path)


def _row_is_complete(fragment: bytes, fields: int, last_column: str, known_lines) -> bool:
    """Whether a last line without its newline is a whole row (not a cut-off one)."""
    if b"\0" in fragment or fragment.count(b",") + 1 != fields:
        return False
    if fragment in known_lines:
        return True
    if any(line.startswith(fragment) for line in known_lines):
        return False          # prefix of a row that is still being appended
    if last_column == "Verified_At":
        return _TIMESTAMP.fullmatch(fragment.rsplit(b",", 1)[-1]) is not None
    return True


def _rewrite_without_damaged_lines(path: Path, fields: int) -> None:
    data = path.read_bytes()
    header, _, body = data.partition(b"\n")
    lines = body.split(b"\n")
    lines.pop()                       # text after the last newline (incomplete or empty)
    kept = [line for line in lines if b"\0" not in line and line.count(b",") + 1 == fields]
    LOG.warning(
        "%s: NUL bytes in the middle of the file; rewriting it without %d damaged line(s)",
        path.name, len(lines) - len(kept),
    )
    _atomic_bytes(path, header + b"\n" + b"".join(line + b"\n" for line in kept))


def _repair_partial_tail(path: Path, known_lines=frozenset()) -> None:
    """Make the file end with a complete line after an interrupted write.

    A trailing fragment that is shorter than a row (fewer fields than the
    header, a cut-off Verified_At, or a prefix of a row in ``known_lines``) or
    that contains NUL bytes is cut off; a whole row that only lacks its newline
    gets the newline. Complete rows are never removed: if well-formed lines
    follow a NUL block, the file is rewritten atomically without the damaged
    line(s) instead.
    """
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return
    if size == 0:
        return
    with path.open("r+b") as handle:
        header = handle.readline(1 << 16)
        complete_header = header.endswith(b"\n")
        fields = header.count(b",") + 1
        last_column = header.rstrip(b"\n").rsplit(b",", 1)[-1].decode(errors="replace")
        window = min(size, _CHUNK)
        while True:
            start = size - window
            handle.seek(start)
            tail = handle.read(window)
            nul = tail.find(b"\0")
            if nul < 0 and tail.endswith(b"\n"):
                return
            newline = tail.rfind(b"\n", 0, nul if nul >= 0 else len(tail))
            if newline >= 0 or start == 0:
                break
            window = min(size, window * 2)
        line_start = start + newline + 1
        if nul >= 0:
            following = tail[nul:].split(b"\n")[1:-1]
            if complete_header and any(
                line and b"\0" not in line and line.count(b",") + 1 == fields for line in following
            ):
                rewrite = True
            else:
                rewrite = False
                LOG.warning("%s: cutting %d byte(s) of NUL-damaged data at the end", path.name, size - line_start)
                handle.truncate(line_start)
                handle.flush(); os.fsync(handle.fileno())
        else:
            rewrite = False
            fragment = tail[newline + 1:]
            if complete_header and line_start > 0 and _row_is_complete(fragment, fields, last_column, known_lines):
                LOG.warning("%s: last row lacked its newline; newline added", path.name)
                handle.seek(size)
                handle.write(b"\n")
            else:
                LOG.warning(
                    "%s: cutting %d byte(s) of an incomplete last line left by an interrupted write",
                    path.name, size - line_start,
                )
                handle.truncate(line_start)
            handle.flush(); os.fsync(handle.fileno())
    if rewrite:
        _rewrite_without_damaged_lines(path, fields)


def _lines_backward(handle, data_start: int, end: int):
    """Yield (offset, line) for the complete lines in [data_start, end), last first."""
    pos, buffer = end, b""
    while True:
        cut = len(buffer)
        while cut > 0:
            found = buffer.rfind(b"\n", 0, cut - 1)
            if found < 0:
                break
            yield pos + found + 1, buffer[found + 1:cut - 1]
            cut = found + 1
        buffer = buffer[:cut]
        if pos <= data_start:
            if cut > 0:
                yield pos, buffer[:cut - 1]
            return
        start = max(data_start, pos - _CHUNK)
        handle.seek(start)
        buffer = handle.read(pos - start) + buffer
        pos = start


def _parse_rows(path: Path, columns, start: int, end: int) -> pd.DataFrame:
    """Parse the data rows in [start, end) with the ledger's header."""
    if end <= start:
        return pd.read_csv(io.BytesIO(_header(columns)))
    with path.open("rb") as handle:
        handle.seek(start)
        data = handle.read(end - start)
    return pd.read_csv(io.BytesIO(_header(columns) + data))


class _BoundedReader(io.RawIOBase):
    def __init__(self, raw, limit: int):
        self._raw, self._left = raw, limit

    def readable(self):
        return True

    def readinto(self, buffer):
        if self._left <= 0:
            return 0
        count = self._raw.readinto(memoryview(buffer)[: self._left])
        self._left -= count
        return count


def _read_complete_csv(path: Path, **kwargs) -> pd.DataFrame:
    """pd.read_csv over all complete lines, ignoring a partial last line."""
    with path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        end = _complete_end(handle, size)
        if end < size:
            LOG.warning("%s: ignoring %d byte(s) of incomplete trailing data", path.name, size - end)
            handle.seek(0)
            return pd.read_csv(io.BufferedReader(_BoundedReader(handle, end)), **kwargs)
    # Passing the path is about twice as fast as passing a Python file object.
    return pd.read_csv(path, **kwargs)


def _read_tail_rows(path: Path, columns, layout: _Layout) -> pd.DataFrame:
    """Parse roughly the last megabyte of complete data rows (at least one row)."""
    window = _CHUNK
    while True:
        start = max(layout.rows_start, layout.end - window)
        with path.open("rb") as handle:
            handle.seek(start)
            data = handle.read(layout.end - start)
        if start > layout.rows_start:
            data = data[data.find(b"\n") + 1:]
        if data or start == layout.rows_start:
            break
        window *= 2
    return pd.read_csv(io.BytesIO(_header(columns) + data))


def _write_rows(path: Path, frame: pd.DataFrame, *, offset: int, header: bool) -> None:
    """Append CSV rows to the end of the file (``offset`` must be the file size)."""
    size = path.stat().st_size if path.exists() else 0
    if offset != size:
        raise ValueError(f"{path.name}: refusing to write at {offset}, file size is {size}")
    _append_bytes(path, frame.to_csv(index=False, header=header).encode("utf-8"))


def _csv_lines(frame: pd.DataFrame, columns, reference: pd.DataFrame | None = None) -> list[bytes]:
    """Serialise rows as CSV lines (no newline). ``reference`` rows are only used so
    that column dtypes, and therefore number formatting, match the former full
    rewrite, which always concatenated new rows with the parsed existing file."""
    if reference is not None and not reference.empty:
        frame = pd.concat([reference, frame], ignore_index=True).iloc[len(reference):]
    if frame.empty:
        return []
    return frame[columns].to_csv(index=False, header=False).encode("utf-8").split(b"\n")[:-1]


# --------------------------------------------------------------------------
# Archive: forecast_history.csv (append-only) + forecast_history.pending.csv
# --------------------------------------------------------------------------

def pending_path(archive_path) -> Path:
    """Sidecar holding the newest issue, which may still be issued again."""
    path = Path(archive_path)
    return path.with_name(f"{path.stem}.pending{path.suffix}")


def _read_pending(side: Path):
    """(frame, lines, issue) of the sidecar; (None, [], None) when it is absent or empty."""
    if not side.exists() or side.stat().st_size == 0:
        return None, [], None
    data = side.read_bytes()
    expected = _header(ARCHIVE_COLUMNS)
    if not data.startswith(expected) or not data.endswith(b"\n"):
        raise _Fallback(f"{side.name} is damaged or has an unexpected header")
    lines = data[len(expected):].split(b"\n")[:-1]
    if not lines:
        return None, [], None
    issues = {line.split(b",", 1)[0] for line in lines}
    if len(issues) != 1 or b"" in issues:
        raise _Fallback(f"{side.name} does not hold exactly one issue time")
    frame = pd.read_csv(io.BytesIO(data))
    return frame, lines, issues.pop().decode()


def _trailing_issue_block(path: Path, layout: _Layout):
    """(offset, issue, lines) of the trailing rows sharing the newest Issued_At.

    Returns (layout.end, None, []) for a file without rows, and None when the
    tail is not sorted by Issued_At or has an empty Issued_At.
    """
    newest, block_start, lines = None, layout.end, []
    with path.open("rb") as handle:
        for offset, line in _lines_backward(handle, layout.rows_start, layout.end):
            issue = line.split(b",", 1)[0]
            if not issue:
                return None
            if newest is None:
                newest = issue
            if issue == newest:
                block_start = offset
                lines.append(line)
                continue
            if issue > newest:
                return None
            break
    return block_start, (newest.decode() if newest else None), lines[::-1]


def _archive_by_full_rewrite(incoming: pd.DataFrame, path: Path, reason: str) -> int:
    """Former algorithm for anomalies: merge everything, then write the archive
    (all but the newest issue) and the sidecar (newest issue) atomically."""
    global _full_key_check
    LOG.warning("%s: full rewrite (%s)", path.name, reason)
    _full_key_check = True
    side = pending_path(path)
    parts, pending_issues = [], set()
    if path.exists() and path.stat().st_size:
        parts.append(_read_complete_csv(path))
    if side.exists() and side.stat().st_size:
        parts.append(_read_complete_csv(side))
        pending_issues = set(parts[-1]["Issued_At"].dropna().astype(str))
    existing = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ARCHIVE_COLUMNS)
    existing = existing.reindex(columns=ARCHIVE_COLUMNS)
    _format_times(existing, ("Issued_At", "Timestamp"))
    existing = existing.drop_duplicates(KEYS, keep="last")
    combined = incoming.copy() if existing.empty else pd.concat([existing, incoming], ignore_index=True)
    before = len(existing)
    combined = combined.drop_duplicates(KEYS, keep="last").sort_values(KEYS)
    newest = combined["Issued_At"].dropna().max()
    is_newest = (combined["Issued_At"] == newest).to_numpy()
    header = _header(ARCHIVE_COLUMNS)
    sidecar_bytes = header + b"".join(l + b"\n" for l in _csv_lines(combined[is_newest], ARCHIVE_COLUMNS))
    archive_bytes = header + b"".join(l + b"\n" for l in _csv_lines(combined[~is_newest], ARCHIVE_COLUMNS))
    if pending_issues and pending_issues != {newest}:
        # The old pending issue moves into the archive: archive first, so that a
        # run killed between the two replacements still has it in the old sidecar.
        _atomic_bytes(path, archive_bytes)
        _atomic_bytes(side, sidecar_bytes)
    else:
        # Newest issue unchanged (or no sidecar yet): sidecar first; if the run
        # dies between the two replacements, the next run sees the newest issue
        # in both files with different rows and repeats this rewrite.
        _atomic_bytes(side, sidecar_bytes)
        _atomic_bytes(path, archive_bytes)
    return max(0, len(combined) - before)


def _archive_incrementally(incoming: pd.DataFrame, path: Path) -> int:
    side = pending_path(path)
    pending, pending_lines, pending_issue = _read_pending(side)
    _repair_partial_tail(path, frozenset(pending_lines))
    layout = _ledger_layout(path, ARCHIVE_COLUMNS)
    if layout is None:
        raise _Fallback("unexpected archive header")
    block = _trailing_issue_block(path, layout) if layout.end > layout.rows_start else (layout.end, None, [])
    if block is None:
        raise _Fallback("archive tail is not sorted by Issued_At")
    _, archived_issue, block_lines = block
    if incoming[KEYS].isna().any(axis=None):
        raise _Fallback("incoming row without a complete key")
    issues = incoming["Issued_At"].unique()
    if len(issues) != 1:
        raise _Fallback("several issue times in one call")
    issue = issues[0]
    header = _header(ARCHIVE_COLUMNS)

    if pending_issue is None:
        if archived_issue is not None and issue <= archived_issue:
            raise _Fallback(f"issue time {issue} is not newer than the newest archived {archived_issue}")
        reference = _parse_rows(path, ARCHIVE_COLUMNS, block[0], layout.end) if block_lines else None
        rows = incoming.drop_duplicates(KEYS, keep="last").sort_values(KEYS)
        _atomic_bytes(side, header + b"".join(l + b"\n" for l in _csv_lines(rows, ARCHIVE_COLUMNS, reference)))
        return len(rows)

    if archived_issue is not None and archived_issue > pending_issue:
        raise _Fallback(f"archive holds {archived_issue}, newer than the pending {pending_issue}")
    if archived_issue == pending_issue and not set(block_lines) <= set(pending_lines):
        raise _Fallback(f"archive and sidecar hold different rows for {pending_issue}")
    if issue < pending_issue:
        raise _Fallback(f"issue time {issue} is older than the pending {pending_issue}")
    _format_times(pending, ("Issued_At", "Timestamp"))

    if issue == pending_issue:
        # Issued again (same last five-minute bucket): newest values win, as
        # before. Only the sidecar changes; the archive is not touched.
        if archived_issue == pending_issue:
            raise _Fallback(f"{issue} was issued again after it was moved to the archive")
        merged = pd.concat([pending, incoming], ignore_index=True)
        merged = merged.drop_duplicates(KEYS, keep="last").sort_values(KEYS)
        _atomic_bytes(side, header + b"".join(l + b"\n" for l in _csv_lines(merged, ARCHIVE_COLUMNS)))
        return len(merged) - len(pending)

    # A newer issue: the pending issue is final. Append its rows to the archive
    # (only rows not already there, so a run killed during or after this
    # append is completed without duplicates), then make the new issue pending.
    present = {_key(line) for line in block_lines} if archived_issue == pending_issue else set()
    missing = [line for line in pending_lines if _key(line) not in present]
    if missing:
        _append_bytes(path, (b"" if layout.has_header else header) + b"".join(l + b"\n" for l in missing))
    rows = incoming.drop_duplicates(KEYS, keep="last").sort_values(KEYS)
    _atomic_bytes(side, header + b"".join(l + b"\n" for l in _csv_lines(rows, ARCHIVE_COLUMNS, pending)))
    return len(rows)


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
    _format_times(incoming, ("Issued_At", "Timestamp"))
    try:
        return _archive_incrementally(incoming, path)
    except _Fallback as exc:
        return _archive_by_full_rewrite(incoming, path, str(exc))


# --------------------------------------------------------------------------
# Verification: forecast_verification.csv (append-only)
# --------------------------------------------------------------------------

def _all_archive_rows(archive_path: Path) -> pd.DataFrame:
    """Every archived row: the archive plus the pending sidecar (sidecar wins)."""
    parts = []
    for path in (archive_path, pending_path(archive_path)):
        if path.exists() and path.stat().st_size:
            parts.append(_read_complete_csv(path))
    if not parts:
        return pd.DataFrame(columns=ARCHIVE_COLUMNS)
    return pd.concat(parts, ignore_index=True).drop_duplicates(KEYS, keep="last")


def _verify_by_full_rewrite(archive_path: Path, weather_data, verification_path: Path, reason: str) -> int:
    """The former algorithm: re-match every matured forecast and rewrite the ledger."""
    LOG.warning("%s: full rewrite (%s)", verification_path.name, reason)
    _ledger_before[str(verification_path)] = (-1, -1)  # the product cache no longer applies
    archive = _all_archive_rows(archive_path)
    if archive.empty:
        return 0
    for column in ("Issued_At", "Timestamp"):
        archive[column] = pd.to_datetime(archive[column], errors="coerce", utc=True)
    weather = _load_weather(weather_data)
    matched = _match(archive[archive["Timestamp"] <= weather["Timestamp"].max()].copy(), weather)
    if matched is None:
        return 0
    previous = (
        _read_complete_csv(verification_path) if verification_path.exists() and verification_path.stat().st_size
        else pd.DataFrame(columns=VERIFICATION_COLUMNS)
    )
    new_verified = matched.reindex(columns=VERIFICATION_COLUMNS)
    for frame in (previous, new_verified):
        _format_times(frame, ("Issued_At", "Timestamp", "Observed_At", "Verified_At"))
    combined = new_verified.copy() if previous.empty else pd.concat(
        [previous, new_verified], ignore_index=True
    )
    before = len(previous)
    combined = combined.drop_duplicates(KEYS, keep="last").sort_values(KEYS)
    _atomic_csv(combined[VERIFICATION_COLUMNS], verification_path)
    return max(0, len(combined) - before)


def _load_weather(weather_data) -> pd.DataFrame:
    weather = pd.read_csv(weather_data) if isinstance(weather_data, (str, os.PathLike)) else weather_data.copy()
    weather = repair_combined_sensor_values(weather)
    weather["Timestamp"] = pd.to_datetime(weather["Timestamp"], errors="coerce", utc=True)
    weather["Combined_Temperature_C"] = pd.to_numeric(weather["Combined_Temperature_C"], errors="coerce")
    weather["Combined_Humidity_percent"] = pd.to_numeric(weather["Combined_Humidity_percent"], errors="coerce")
    return weather.dropna(subset=["Timestamp", "Combined_Temperature_C", "Combined_Humidity_percent"]).sort_values("Timestamp")


def _match(matured: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame | None:
    """Pair matured forecasts with the nearest observation within 3 minutes."""
    if matured.empty:
        return None
    observed = weather[["Timestamp", "Combined_Temperature_C", "Combined_Humidity_percent"]].rename(columns={
        "Timestamp": "Observed_At", "Combined_Temperature_C": "Actual_Temperature_C",
        "Combined_Humidity_percent": "Actual_Humidity_percent",
    })
    matched = pd.merge_asof(
        matured.sort_values("Timestamp"), observed, left_on="Timestamp",
        right_on="Observed_At", direction="nearest", tolerance=pd.Timedelta(minutes=3),
    ).dropna(subset=["Observed_At"])
    if matched.empty:
        return None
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
    return matched


def _archive_rows_issued_since(path: Path, layout: _Layout, bound: pd.Timestamp):
    """Rows of the Issued_At-sorted archive issued at or after ``bound``.

    Returns (frame, complete) where complete means the whole archive was read,
    or None when the tail is not sorted by Issued_At.
    """
    if pd.isna(bound):
        return None
    bound_text = bound.strftime(TIME_FORMAT).encode()
    start, later = layout.end, None
    with path.open("rb") as handle:
        for offset, line in _lines_backward(handle, layout.rows_start, layout.end):
            issue = line.split(b",", 1)[0]
            if not issue or (later is not None and issue > later):
                return None
            later = issue
            if issue < bound_text:
                break
            start = offset
    return _parse_rows(path, ARCHIVE_COLUMNS, start, layout.end), start <= layout.rows_start


def _verified_window(path: Path, layout: _Layout, latest: pd.Timestamp):
    """Keys of the ledger rows that can collide with pending forecasts.

    Returns (watermark, since, known, stamp): watermark is the newest
    Verified_At, since the Verified_At of the newest batch at least RETRY_WINDOW
    older (None: from the start of the file), known the keys of every row
    verified after ``since``, and stamp the Verified_At for rows appended in this
    run (``latest`` here; see _full_verified_keys). Verified_At does not decrease from one appended row to the next,
    and every row has Timestamp <= Verified_At, so every row with
    Timestamp > since is in known. Every scanned row is checked; a Verified_At
    later than ``latest`` (this run's newest observation), malformed or out of
    order, or a stopping row whose Timestamp is later than its Verified_At,
    makes this run compare keys with the whole ledger instead.
    """
    empty = pd.MultiIndex.from_tuples([], names=KEYS)
    if not layout.has_header or layout.end <= layout.rows_start:
        return None, None, empty, latest
    latest_text = latest.strftime(TIME_FORMAT).encode()
    with path.open("rb") as handle:
        handle.seek(layout.rows_start)
        first = handle.readline().rstrip(b"\n").rsplit(b",", 1)[-1]
        lines = _lines_backward(handle, layout.rows_start, layout.end)
        newest = next(lines)[1].rsplit(b",", 1)[-1]
        if not (_TIMESTAMP.fullmatch(first) and _TIMESTAMP.fullmatch(newest)):
            LOG.warning("%s: malformed Verified_At in the first or last row; reading every key", path.name)
            return _full_verified_keys(path, latest)
        if newest > latest_text:
            LOG.warning(
                "%s: last Verified_At %s is later than the newest observation %s; reading every key",
                path.name, newest.decode(), latest,
            )
            return _full_verified_keys(path, latest)
        watermark = pd.Timestamp(newest.decode())
        threshold = (watermark - RETRY_WINDOW).strftime(TIME_FORMAT).encode()
        # A first row later than the newest observation is ignored here: it
        # cannot show that no row is old enough, so the end is scanned instead.
        if first <= threshold or first > latest_text:
            handle.seek(0)
            known, later = [], newest
            scan = _lines_backward(handle, layout.rows_start, layout.end)
            for _, line in scan:
                stamp = line.rsplit(b",", 1)[-1]
                if not _TIMESTAMP.fullmatch(stamp):
                    LOG.warning("%s: malformed Verified_At %r in the last rows; reading every key", path.name, stamp[:40])
                    return _full_verified_keys(path, latest)
                if stamp > latest_text:
                    LOG.warning(
                        "%s: Verified_At %s in the last rows is later than the newest observation %s; reading every key",
                        path.name, stamp.decode(), latest,
                    )
                    return _full_verified_keys(path, latest)
                if stamp > later:
                    LOG.warning("%s: Verified_At decreases; reading every key", path.name)
                    return _full_verified_keys(path, latest)
                later = stamp
                if stamp <= threshold:
                    # The stopping row must be consistent: its own target time
                    # not later than its Verified_At, and the row before it not
                    # newer; a damaged, too old Verified_At would otherwise end
                    # the scan early.
                    target = line.split(b",", 2)[1]
                    if not _TIMESTAMP.fullmatch(target) or target > stamp:
                        LOG.warning(
                            "%s: stopping row has Timestamp %r later than its Verified_At %r; reading every key",
                            path.name, target[:40], stamp[:40],
                        )
                        return _full_verified_keys(path, latest)
                    preceding = next(scan, None)
                    if preceding is not None:
                        before = preceding[1].rsplit(b",", 1)[-1]
                        if not _TIMESTAMP.fullmatch(before) or before > stamp:
                            LOG.warning(
                                "%s: Verified_At %r is out of order with the row before it; reading every key",
                                path.name, stamp[:40],
                            )
                            return _full_verified_keys(path, latest)
                    return watermark, pd.Timestamp(stamp.decode()), pd.MultiIndex.from_tuples(known, names=KEYS), latest
                known.append(_key(line))
    return _full_verified_keys(path, latest)


def _full_verified_keys(path: Path, latest: pd.Timestamp):
    """Every key in the ledger, plus watermark and stamp.

    Returns (watermark, None, known, stamp). Verified_At values later than
    ``latest`` (this run's newest observation) are ignored for the watermark.
    stamp is the Verified_At for rows appended in this run: ``latest``, or the
    highest ignored Verified_At whose row's Observed_At is also later than
    ``latest`` if that is higher. Such a row was matched with an observation
    that is no longer in all_data.csv, so the observations were rolled back;
    stamping new rows with that value keeps Verified_At non-decreasing in the
    file. A damaged Verified_At (for example 2030) on a row whose Observed_At
    is still present is never used as the stamp.
    """
    frame = _read_complete_csv(path, usecols=KEYS + ["Observed_At", "Verified_At"])
    stamps = pd.to_datetime(frame["Verified_At"], errors="coerce", utc=True)
    future = (stamps > latest).to_numpy()
    stamp = latest
    if future.any():
        LOG.warning(
            "%s: %d Verified_At value(s) later than the newest observation %s are ignored (for example %s)",
            path.name, int(future.sum()), latest, ", ".join(frame.loc[future, "Verified_At"].astype(str).unique()[:3]),
        )
        observed = pd.to_datetime(frame["Observed_At"], errors="coerce", utc=True)
        rolled_back = future & (observed > latest).to_numpy()
        if rolled_back.any():
            stamp = max(latest, stamps[rolled_back].max())
        stamps = stamps[~future]
    return stamps.max(), None, pd.MultiIndex.from_frame(frame[KEYS]), stamp


def verify_matured_forecasts(archive_path, weather_data, verification_path) -> int:
    """Match passed target times to the closest raw observation within 3 minutes.

    Pending forecasts are archived rows (archive plus sidecar) whose target time
    is later than ``since`` (see _verified_window), not later than the newest
    observation, and whose key is not yet in the ledger. Unmatched rows are
    retried while their target is inside that window (at least 30 minutes), as
    the former code retried them on every run; rows left out by an interrupted
    append are found again the same way.

    The pending sidecar issue is included. Ingest runs concurrently with this
    pipeline, so the observations read here can be newer than the ones the
    forecaster used, and the newest issue's first targets can already have
    passed. That issue can no longer be issued again then: the next forecaster
    read sees at least these observations, so its five-minute bucket is later.

    Verified_At of appended rows is this run's newest observation, except while
    all_data.csv is rolled back behind the ledger: then it is the ledger
    watermark (see _full_verified_keys), so that it never decreases.
    """
    global _full_key_check
    archive_path, verification_path = Path(archive_path), Path(verification_path)
    _ledger_before[str(verification_path)] = _file_mark(verification_path)
    side = pending_path(archive_path)
    try:
        _, pending_lines, _ = _read_pending(side)
    except _Fallback as exc:
        return _verify_by_full_rewrite(archive_path, weather_data, verification_path, str(exc))
    if not archive_path.exists() and not pending_lines:
        return 0
    _repair_partial_tail(archive_path, frozenset(pending_lines))
    _repair_partial_tail(verification_path)
    archive_layout = _ledger_layout(archive_path, ARCHIVE_COLUMNS)
    if archive_layout is None:
        return _verify_by_full_rewrite(archive_path, weather_data, verification_path, "unexpected archive header")
    weather = _load_weather(weather_data)
    latest = weather["Timestamp"].max()
    if pd.isna(latest):
        return 0
    layout = _ledger_layout(verification_path, VERIFICATION_COLUMNS)
    if layout is None:
        return _verify_by_full_rewrite(archive_path, weather_data, verification_path, "unexpected ledger header")

    # Verified_At values later than ``latest`` (damaged, or written before the
    # observations were rolled back) are ignored; that run compares every key.
    _, since, known, stamp = _verified_window(verification_path, layout, latest)
    if _full_key_check and since is not None:
        LOG.warning("%s: comparing keys with the whole ledger after an archive rewrite", verification_path.name)
        _, since, known, stamp = _full_verified_keys(verification_path, latest)
    if since is not None and pd.isna(since):
        LOG.warning("%s: retry window start is not a valid time; comparing keys with the whole ledger", verification_path.name)
        _, since, known, stamp = _full_verified_keys(verification_path, latest)

    archive, complete = None, False
    if since is not None and archive_layout.end > archive_layout.rows_start:
        found = _archive_rows_issued_since(archive_path, archive_layout, since - VERIFY_LOOKBACK)
        if found is not None:
            archive, complete = found
            span = (pd.to_datetime(archive["Timestamp"], errors="coerce", utc=True)
                    - pd.to_datetime(archive["Issued_At"], errors="coerce", utc=True)).max()
            if not complete and pd.notna(span) and span >= VERIFY_LOOKBACK:
                LOG.warning("%s: horizon reaches the %s look-back; reading the whole archive", archive_path.name, VERIFY_LOOKBACK)
                archive = None
    if archive is None:
        archive = (
            _read_complete_csv(archive_path) if archive_layout.end > archive_layout.rows_start
            else pd.DataFrame(columns=ARCHIVE_COLUMNS)
        )
    if pending_lines:
        archive = pd.concat([archive, pd.read_csv(io.BytesIO(_header(ARCHIVE_COLUMNS) + b"".join(l + b"\n" for l in pending_lines)))], ignore_index=True)
        archive = archive.drop_duplicates(KEYS, keep="last")
    if archive.empty:
        _full_key_check = False
        return 0
    archive = archive[~pd.MultiIndex.from_frame(archive[KEYS].astype(object)).isin(known)]
    for column in ("Issued_At", "Timestamp"):
        archive[column] = pd.to_datetime(archive[column], errors="coerce", utc=True)
    due = archive["Timestamp"] <= latest
    if since is not None:
        due &= archive["Timestamp"] > since
    matched = _match(archive[due].copy(), weather)
    if matched is not None and stamp > latest:
        # all_data.csv was rolled back behind the ledger: keep Verified_At
        # non-decreasing by stamping with the ledger watermark (see above).
        LOG.warning(
            "%s: newest observation %s is behind the ledger; rows verified now get Verified_At %s (ledger watermark)",
            verification_path.name, latest, stamp,
        )
        matched["Verified_At"] = stamp
    recent = _read_tail_rows(verification_path, VERIFICATION_COLUMNS, layout) if layout.end > layout.rows_start else None
    added = 0 if matched is None else _append_verified(matched, recent, verification_path, layout)
    _full_key_check = False
    return added


def _append_verified(matched: pd.DataFrame, recent: pd.DataFrame | None, path: Path, layout: _Layout) -> int:
    new_verified = matched.reindex(columns=VERIFICATION_COLUMNS)
    _format_times(new_verified, ("Issued_At", "Timestamp", "Observed_At", "Verified_At"))
    if recent is not None and not recent.empty:
        # Concatenate with existing rows so that column dtypes, and therefore
        # the number formatting, are the same as in the former full rewrite.
        _format_times(recent, ("Issued_At", "Timestamp", "Observed_At", "Verified_At"))
        new_verified = pd.concat([recent, new_verified], ignore_index=True).iloc[len(recent):]
    new_verified = new_verified.drop_duplicates(KEYS, keep="last").sort_values(KEYS)
    if new_verified.empty:
        return 0
    _write_rows(path, new_verified[VERIFICATION_COLUMNS], offset=layout.end, header=not layout.has_header)
    return len(new_verified)


# --------------------------------------------------------------------------
# Product cache
#
# The all-time metrics and the leaderboard need every ledger row, the other
# products only the last 30 days. Two dotfiles beside the ledger avoid reading
# all of it on every run; both can be deleted at any time:
#   .<ledger>.cache.rows  the scored rows of the last 30 days, fixed-width binary
#   .<ledger>.cache.npz   running all-time sums, and which ledger bytes they cover
# Sums are added up row by row in ledger order, so continuing them gives exactly
# the result of starting again. They are used only if the ledger had the size and
# modification time recorded by the previous run before this run appended to it,
# its last bytes and the checksum of the cached rows match, and every new row has
# a later target than all rows before (which also means that a forecast and its
# persistence partner are always in the same batch). Otherwise, and once a day,
# everything is rebuilt from the ledger. The ledger itself is only read.
# --------------------------------------------------------------------------

CACHE_VERSION = 1
CACHE_KEEP = pd.Timedelta(days=30)      # the longest scope that is computed from rows
CACHE_MAX_AGE = pd.Timedelta(hours=24)
_TAIL_CHECK = 1 << 16
_VALUES = [
    "Temperature_Absolute_Error_C", "Temperature_Squared_Error_C2", "Temperature_Error_C",
    "Temperature_Interval_Hit", "Humidity_Absolute_Error_percent", "Humidity_Squared_Error_percent2",
    "Humidity_Error_percent", "Humidity_Interval_Hit",
]
_ROW = np.dtype(
    [("Issued_At", "<i8"), ("Timestamp", "<i8"), ("Model", "u1"), ("Horizon_Minutes", "<i4")]
    + [(name, "u1" if name.endswith("_Hit") else "<f8") for name in PRODUCT_COLUMNS[4:]]
)
_PERIOD_US = 6 * 3600 * 1_000_000
# (size, mtime) of a ledger when verify_matured_forecasts() of this process
# started, i.e. before it appended anything.
_ledger_before: dict = {}


class _NotCacheable(Exception):
    """The ledger holds something the cache cannot represent exactly."""


@dataclass
class _Totals:
    """Running sums; each table is (sorted int64 keys, float64 rows [count, sums...])."""
    models: list
    first: int
    latest: int
    horizons: tuple   # key model * 100000 + horizon; count and _VALUES
    pairs: tuple      # key model; count, abs. errors (T, H), persistence's (T, H)
    periods: tuple    # key six-hour period * 256 + model; as pairs


def _file_mark(path: Path) -> tuple:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return (0, 0)
    return (stat.st_size, stat.st_mtime_ns)


def _cache_paths(path: Path) -> tuple:
    return path.with_name(f".{path.name}.cache.npz"), path.with_name(f".{path.name}.cache.rows")


def _product_frame(source, **kwargs) -> pd.DataFrame:
    """Scored rows in file order, with parsed times and numbers."""
    # Only the columns used below are read, and the three key columns as
    # categories: the ledger has millions of rows and most of the memory went
    # into text columns that no product uses.
    options = dict(usecols=PRODUCT_COLUMNS, dtype={key: "category" for key in KEYS})
    frame = _read_complete_csv(source, **options) if isinstance(source, Path) else pd.read_csv(source, **options)
    # A forecast without a value (seasonal when the observation 24 hours earlier
    # is missing) cannot be scored; its interval "miss" and its persistence
    # partner must not be counted either. The ledger keeps the row.
    frame = frame.dropna(subset=["Predicted_Temperature_C", "Predicted_Humidity_percent"])
    for column in ("Issued_At", "Timestamp"):
        times = pd.Series(pd.to_datetime(frame[column].cat.categories, errors="coerce", utc=True))
        frame[column] = times.reindex(frame[column].cat.codes).array  # code -1 (missing) gives NaT
    frame["Model"] = frame["Model"].astype(object)
    for column in PRODUCT_COLUMNS:
        if column not in KEYS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _to_rows(frame: pd.DataFrame, models: list) -> np.ndarray:
    """Frame as fixed-width rows; new model names are added to ``models``."""
    rows = np.empty(len(frame), dtype=_ROW)
    if frame.empty:
        return rows
    if frame[KEYS].isna().any(axis=None):
        raise _NotCacheable("row without a complete key")
    numbers = [column for column in PRODUCT_COLUMNS if column not in KEYS]
    if not np.isfinite(frame[numbers].to_numpy(dtype=float)).all():
        raise _NotCacheable("row with a missing or non-finite value")
    codes, names = pd.factorize(frame["Model"])
    models.extend(name for name in names if name not in models)
    if len(models) > 255:
        raise _NotCacheable("too many model names")
    rows["Model"] = np.array([models.index(name) for name in names])[codes]
    for column in ("Issued_At", "Timestamp"):
        rows[column] = frame[column].dt.as_unit("us").astype("int64").to_numpy()
    for column in numbers:
        rows[column] = frame[column].to_numpy()
        if not np.array_equal(rows[column], frame[column].to_numpy()):
            raise _NotCacheable(f"unexpected value in {column}")
    return rows


def _from_rows(rows: np.ndarray, models: list) -> pd.DataFrame:
    """The rows as a frame in key order."""
    data = {}
    for column in PRODUCT_COLUMNS:
        if column in ("Issued_At", "Timestamp"):
            data[column] = pd.to_datetime(rows[column], unit="us", utc=True)
        elif column == "Model":
            data[column] = np.array(models, dtype=object)[rows[column]]
        else:
            data[column] = rows[column].astype("float64" if rows[column].dtype.kind == "f" else "int64")
    # Appended batches are sorted per batch only; the key order makes the
    # floating-point sums independent of how the rows were appended.
    return pd.DataFrame(data).sort_values(KEYS).reset_index(drop=True)


def _add_up(table, keys: np.ndarray, columns: list) -> tuple:
    """Continue the per-key sums of ``table`` with new rows, one row after the other."""
    old_keys, old = table if table is not None else (np.empty(0, "int64"), np.empty((0, len(columns) + 1)))
    all_keys, group = np.unique(np.concatenate([old_keys, keys]), return_inverse=True)
    out = np.empty((len(all_keys), len(columns) + 1))
    for i, column in enumerate([np.ones(len(keys)), *columns]):
        out[:, i] = np.bincount(group, weights=np.concatenate([old[:, i], column]), minlength=len(all_keys))
    return all_keys, out


def _add_rows(totals: _Totals | None, rows: np.ndarray, models: list) -> _Totals:
    if not len(rows):
        return totals
    model = rows["Model"].astype("int64")
    horizons = _add_up(totals and totals.horizons, model * 100000 + rows["Horizon_Minutes"], [rows[c] for c in _VALUES])
    errors = ["Temperature_Absolute_Error_C", "Humidity_Absolute_Error_percent"]
    frame = pd.DataFrame({name: rows[name] for name in ["Issued_At", "Timestamp", *errors]})
    base = models.index("persistence") if "persistence" in models else -1
    paired = frame.assign(model=model).merge(
        frame[model == base], on=["Issued_At", "Timestamp"], how="inner", suffixes=("", "_persistence"))
    columns = [paired[name].to_numpy() for name in [*errors, *(f"{name}_persistence" for name in errors)]]
    code = paired["model"].to_numpy()
    first, latest = int(rows["Timestamp"].min()), int(rows["Timestamp"].max())
    return _Totals(
        models, first if totals is None else min(first, totals.first),
        latest if totals is None else max(latest, totals.latest), horizons,
        _add_up(totals and totals.pairs, code, columns),
        _add_up(totals and totals.periods, paired["Timestamp"].to_numpy() // _PERIOD_US * 256 + code, columns),
    )


def _tail_checksum(path: Path, end: int) -> int:
    with path.open("rb") as handle:
        handle.seek(max(0, end - _TAIL_CHECK))
        return zlib.crc32(handle.read(end - handle.tell()))


def _save_cache(path: Path, totals: _Totals, *, end: int, mark: tuple, built: str,
                rows: np.ndarray, kept_bytes: int, kept_checksum: int) -> None:
    """Append ``rows`` after the first ``kept_bytes`` of the rows file (0: new file), then the state."""
    state_path, rows_path = _cache_paths(path)
    data = rows.tobytes()
    if kept_bytes:
        with rows_path.open("r+b") as handle:
            handle.truncate(kept_bytes)
            handle.seek(kept_bytes)
            handle.write(data)
            handle.flush(); os.fsync(handle.fileno())
    else:
        _atomic_bytes(rows_path, data)
    state = {
        "version": CACHE_VERSION, "row_format": repr(_ROW.descr), "end": end, "mark": list(mark), "built": built,
        "tail_checksum": _tail_checksum(path, end), "rows_bytes": kept_bytes + len(data),
        "rows_checksum": zlib.crc32(data, kept_checksum), "models": totals.models,
        "first": totals.first, "latest": totals.latest,
    }
    arrays = {}
    for name in ("horizons", "pairs", "periods"):
        arrays[f"{name}_keys"], arrays[name] = getattr(totals, name)
    buffer = io.BytesIO()
    np.savez(buffer, state=np.array(json.dumps(state)), **arrays)
    _atomic_bytes(state_path, buffer.getvalue())


def _load_cache(path: Path, end: int, before: tuple):
    """(state, totals, rows) if the cache describes the ledger as it was; raises ValueError otherwise."""
    state_path, rows_path = _cache_paths(path)
    if not state_path.exists():
        raise ValueError("no cache")
    try:
        with np.load(state_path, allow_pickle=False) as stored:
            state = json.loads(str(stored["state"]))
            tables = [(stored[f"{name}_keys"], stored[name]) for name in ("horizons", "pairs", "periods")]
        if state["version"] != CACHE_VERSION or state["row_format"] != repr(_ROW.descr):
            raise ValueError("other cache version")
        if tuple(state["mark"]) != before or state["end"] > end:
            raise ValueError("ledger changed outside this pipeline")
        if state["tail_checksum"] != _tail_checksum(path, state["end"]):
            raise ValueError("ledger content differs")
        with rows_path.open("rb") as handle:
            data = handle.read(state["rows_bytes"])
        if len(data) != state["rows_bytes"] or zlib.crc32(data) != state["rows_checksum"]:
            raise ValueError("cached rows damaged")
        totals = _Totals(list(state["models"]), state["first"], state["latest"], *tables)
        return state, totals, np.frombuffer(data, dtype=_ROW)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"unreadable cache: {type(exc).__name__}") from exc


def _same_totals(a: _Totals, b: _Totals) -> bool:
    return (a.first, a.latest) == (b.first, b.latest) and a.models == b.models and all(
        np.array_equal(x, y) for name in ("horizons", "pairs", "periods")
        for x, y in zip(getattr(a, name), getattr(b, name)))


def _continue_cache(path: Path, layout: _Layout, before: tuple):
    """Totals and recent rows from the cache plus the ledger rows after it."""
    state, totals, kept = _load_cache(path, layout.end, before)
    models = list(totals.models)
    with path.open("rb") as handle:
        handle.seek(state["end"])
        data = handle.read(layout.end - state["end"])
    new = _to_rows(_product_frame(io.BytesIO(_header(VERIFICATION_COLUMNS) + data)), models)
    if len(new) and new["Timestamp"].min() <= totals.latest:
        raise ValueError("a new row has an earlier target than cached rows")
    return state, _add_rows(totals, new, models), kept, new


def _product_data(path: Path, layout: _Layout):
    """(totals, rows of at least the last 30 days), from the cache where possible."""
    current = _file_mark(path)
    before = _ledger_before.pop(str(path), current)
    now = pd.Timestamp.now(tz="UTC")
    cached = None
    try:
        cached = _continue_cache(path, layout, before)
        state, totals, kept, new = cached
        age = now - pd.Timestamp(state["built"])
        reason = None if pd.Timedelta(0) <= age < CACHE_MAX_AGE else "daily rebuild"
    except ValueError as exc:
        reason = str(exc)
    if reason is None:
        save = dict(built=state["built"], rows=new, kept_bytes=state["rows_bytes"], kept_checksum=state["rows_checksum"])
        rows = np.concatenate([kept, new])
    else:
        LOG.info("%s: reading the whole ledger (%s)", path.name, reason)
        models = []
        everything = _to_rows(_product_frame(path), models)
        totals = _add_rows(None, everything, models)
        if totals is None:
            return None, everything
        if cached is not None and not _same_totals(cached[1], totals):
            LOG.warning("%s: the cached sums differed from the ledger; replaced", path.name)
        rows = everything[everything["Timestamp"] >= totals.latest - CACHE_KEEP // pd.Timedelta(microseconds=1)]
        save = dict(built=now.isoformat(), rows=rows, kept_bytes=0, kept_checksum=0)
    if reason is not None or len(new) or before != current:
        try:
            _save_cache(path, totals, end=layout.end, mark=current, **save)
        except OSError as exc:
            LOG.warning("%s: product cache not saved: %s", path.name, exc)
    return totals, rows


def _all_time_metrics(totals: _Totals) -> dict:
    """What _scope_metrics() gives for every ledger row."""
    output = {"models": {}, "bias_correction_candidates": {}}
    keys, table = totals.horizons
    pair_keys, pairs = totals.pairs
    for name in sorted(totals.models):
        code = totals.models.index(name)
        horizons, bias, total = {}, {}, 0
        for key in np.flatnonzero(keys // 100000 == code):
            horizon, count = int(keys[key] % 100000), int(table[key, 0])
            t_abs, t_sq, t_err, t_hit, h_abs, h_sq, h_err, h_hit = (float(v) for v in table[key, 1:] / count)
            total += count
            horizons[str(horizon)] = {
                "count": count,
                "temperature_mae_c": t_abs, "temperature_rmse_c": float(np.sqrt(t_sq)), "temperature_bias_c": t_err,
                "temperature_interval_coverage": t_hit,
                "humidity_mae_percent": h_abs, "humidity_rmse_percent": float(np.sqrt(h_sq)),
                "humidity_bias_percent": h_err, "humidity_interval_coverage": h_hit,
            }
            if horizon in (60, 180, 300):
                bias[str(horizon)] = {"temperature_c": t_err, "humidity_percent": h_err, "count": count}
        skills = [None, None]
        for row in pairs[pair_keys == code]:
            t_model, h_model, t_base, h_base = row[1:] / row[0]
            skills = [float(m / b) if b > 0 else None for m, b in ((t_model, t_base), (h_model, h_base))]
        output["models"][name] = {
            "count": total, "temperature_skill_vs_persistence": skills[0],
            "humidity_skill_vs_persistence": skills[1], "horizons": horizons,
        }
        output["bias_correction_candidates"][name] = bias
    return output


def _leaderboard_series(totals: _Totals) -> dict:
    """{model: (six-hour periods, combined error relative to persistence)}"""
    series = {}
    keys, table = totals.periods
    means = table[:, 1:] / table[:, :1]
    for name in sorted(totals.models):
        rows = np.flatnonzero((keys % 256 == totals.models.index(name)) & (means[:, 2] > 0) & (means[:, 3] > 0))
        if len(rows):
            series[name] = (
                tuple(pd.to_datetime(keys[rows] // 256 * _PERIOD_US, unit="us", utc=True)),
                tuple(0.5 * (means[rows, 0] / means[rows, 2] + means[rows, 1] / means[rows, 3])),
            )
    return series


# --------------------------------------------------------------------------
# Products
# --------------------------------------------------------------------------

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


def _log_ticks(low: float, high: float) -> list[float]:
    """1-2-5 ticks inside [low, high]; only powers of ten (thinned) over wide ranges."""
    first, last = int(np.floor(np.log10(low))), int(np.ceil(np.log10(high)))
    if last - first <= 4:
        ticks = [m * 10.0 ** e for e in range(first, last + 1) for m in (1, 2, 5)]
    else:
        step = max(1, -(-(last - first + 1) // 10))
        ticks = [10.0 ** e for e in range(first, last + 1, step)]
    return [t for t in ticks if low <= t <= high] or [1.0]


def _draw_leaderboard(series: dict, path) -> None:
    """Six-hour combined error ratios on a log axis limited to a robust range.

    The axis spans the 2nd-98th percentile of all non-persistence scores
    (always including 1.0), widened by 15 %. Scores outside are drawn as
    triangles on the axis edge and listed in the subtitle.
    """
    fig, ax = plt.subplots(figsize=(13, 6))
    scores = np.array([y for model, (_, ys) in series.items() if model != "persistence" for y in ys], dtype=float)
    scores = scores[np.isfinite(scores) & (scores > 0)]
    if scores.size:
        p_low, p_high = np.percentile(scores, [2, 98])
        low, high = min(p_low, 1.0) / 1.15, max(p_high, 1.0) * 1.15
    above, below = [], []
    for model, (x, y) in series.items():
        color = MODEL_COLORS.get(model, COLORS["muted"])
        if not scores.size:
            ax.plot(x, y, marker="o", label=model, color=color)
            continue
        x, y = np.asarray(x), np.asarray(y, dtype=float)
        over, under = y > high, y < low
        inside = np.flatnonzero(~over & ~under)
        ax.plot(x, np.clip(y, low, high), marker="o", markevery=list(inside), label=model, color=color)
        for mask, edge, marker, store in ((over, high, "^", above), (under, low, "v", below)):
            if mask.any():
                ax.scatter(x[mask], np.full(mask.sum(), edge), marker=marker, s=80, color=color,
                           edgecolors=COLORS["text"], linewidths=.8, zorder=6, clip_on=False)
                pick = np.argmax(y[mask]) if marker == "^" else np.argmin(y[mask])
                store.append((model, int(mask.sum()), y[mask][pick], pd.Timestamp(x[mask][pick])))
    ax.axhline(1.0, color=COLORS["white"], linestyle="--", linewidth=1, label="Persistence level")
    ax.set_xlabel("Target time (six-hour windows)")
    add_figure_header(fig, "LIVE MODEL LEADERBOARD OVER TIME  |  LOWER IS BETTER")
    top = .945
    if scores.size:
        ax.set_yscale("log")
        ax.set_ylim(low, high)
        ax.yaxis.set_major_locator(FixedLocator(_log_ticks(low, high)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylabel("Combined error relative to persistence (log scale)")

        def describe(items, word):
            if not items:
                return f"{word}: none"
            parts = [f"{m} {n} (extreme {v:.3g} at {t:%Y-%m-%d %H:%M} UTC)" for m, n, v, t in items]
            return f"{word}: " + "; ".join(parts)

        off = sum(n for _, n, _, _ in above + below)
        lines = [
            f"Log scale. Axis limited to the 2nd–98th percentile of the {scores.size} model scores "
            f"({p_low:.3g}–{p_high:.3g}), widened 15 %. {off} score(s) outside that range are drawn as ▲/▼ on the axis edge.",
            *textwrap.wrap(f"Off-scale {describe(above, f'above {high:.3g}')}.", 190),
            *textwrap.wrap(f"Off-scale {describe(below, f'below {low:.3g}')}.", 190),
        ]
        fig.text(.024, .937, "\n".join(lines), fontsize=8, color=COLORS["text"], ha="left", va="top", linespacing=1.35)
        top = .935 - .033 * len(lines)
    else:
        ax.set_ylabel("Combined error relative to persistence")
    ax.grid(alpha=.3); ax.legend(ncol=2); fig.autofmt_xdate(); fig.tight_layout(rect=(0, 0, 1, top), pad=.7)
    tmp = f"{path}.tmp.png"; fig.savefig(tmp, dpi=120); plt.close(fig); os.replace(tmp, path)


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
    layout = _ledger_layout(path, VERIFICATION_COLUMNS)
    totals = None
    try:
        if layout is None or layout.end != path.stat().st_size:
            raise _NotCacheable("unexpected header or an incomplete last line")
        totals, rows = _product_data(path, layout)
        frame = _from_rows(rows, totals.models if totals else [])
    except _NotCacheable as exc:
        LOG.warning("%s: computing from every row without the cache (%s)", path.name, exc)
        frame = _product_frame(path).sort_values(KEYS).reset_index(drop=True)
    if frame.empty:
        metrics = {"status": "collecting", "verified_forecasts": 0, "scopes": {}}
        _atomic_json(metrics, Path(metrics_path)); placeholders("Collecting the first completed forecasts…"); return metrics
    latest = frame["Timestamp"].max()
    scopes = {}
    for label, delta in (("24_hours", "24h"), ("7_days", "7d"), ("30_days", "30d"), ("all", None)):
        if delta is None and totals is not None:
            scopes[label] = _all_time_metrics(totals)
            continue
        subset = frame if delta is None else frame[frame["Timestamp"] >= latest - pd.Timedelta(delta)]
        scopes[label] = _scope_metrics(subset)
    count = len(frame) if totals is None else int(totals.horizons[1][:, 0].sum())
    first = frame["Timestamp"].min() if totals is None else pd.Timestamp(totals.first, unit="us", tz="UTC")
    metrics = {"status": "active", "generated_at": pd.Timestamp.now(tz="UTC").isoformat(), "verified_forecasts": count, "first_target": first.isoformat(), "latest_target": latest.isoformat(), "scopes": scopes}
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

    if leaderboard_plot and totals is not None:
        _draw_leaderboard(_leaderboard_series(totals), leaderboard_plot)
    elif leaderboard_plot:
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
        series = {}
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
                series[model] = tuple(zip(*points))
        _draw_leaderboard(series, leaderboard_plot)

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
