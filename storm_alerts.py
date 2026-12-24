#!/usr/bin/env python3
"""Persist official NWS storm alerts for the station point.

The alert archive is deliberately separate from the station-derived storm
score.  Rendering uses the local archive and therefore never depends on NOAA
being reachable while a page is requested.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd


ALERT_COLUMNS = [
    "Alert_ID", "Source", "Event", "Category", "Severity", "Certainty", "Urgency",
    "Sent", "Effective", "Onset", "Ends", "Expires", "Status", "Headline",
    "Description", "Instruction", "Sender", "Retrieved_At",
    "Message_Type", "References",
]
# After this long without a successful fetch, "no alert" is not known any more.
MAX_STATUS_AGE = pd.Timedelta(minutes=30)
STORM_EVENTS = {
    "Tornado Warning": "tornado_warning",
    "Tornado Watch": "tornado_watch",
    "Severe Thunderstorm Warning": "severe_thunderstorm_warning",
    "Severe Thunderstorm Watch": "severe_thunderstorm_watch",
    "Special Weather Statement": "special_weather_statement",
}
TRACKED_CATEGORIES = set(STORM_EVENTS.values())


def load_station_coordinates(base_dir: str | Path) -> tuple[float, float] | None:
    """Read private config first, with environment variables as an override."""
    latitude = os.environ.get("WEATHER_STATION_LATITUDE")
    longitude = os.environ.get("WEATHER_STATION_LONGITUDE")
    if latitude is None or longitude is None:
        path = Path(base_dir) / "config" / "storm_alerts.json"
        if not path.exists():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        latitude, longitude = value.get("latitude"), value.get("longitude")
    try:
        latitude, longitude = float(latitude), float(longitude)
    except (TypeError, ValueError):
        return None
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        return None
    return latitude, longitude


def fetch_nws_alerts(latitude: float, longitude: float, timeout: int = 20) -> list[dict]:
    """Fetch alerts issued in the NWS API's rolling seven-day window."""
    url = f"https://api.weather.gov/alerts?point={latitude:.5f},{longitude:.5f}"
    # curl's --max-time plus the parent timeout provides a real wall-clock
    # boundary even when DNS or TLS setup stalls before a Python socket exists.
    result = subprocess.run(
        [
            "/usr/bin/curl", "--silent", "--show-error", "--fail",
            "--max-time", str(timeout), "--header", "Accept: application/geo+json",
            "--user-agent", "Tempestas personal weather station (nialljmiller.com)", url,
        ],
        check=True, capture_output=True, text=True, timeout=timeout + 5,
    )
    payload = json.loads(result.stdout)
    return payload.get("features", [])


def _alert_row(feature: dict, retrieved_at: pd.Timestamp) -> dict | None:
    properties = feature.get("properties") or {}
    event = properties.get("event")
    if event not in STORM_EVENTS or properties.get("status") not in (None, "Actual"):
        return None  # other statuses are Test, Exercise, System and Draft
    return {
        "Alert_ID": properties.get("id") or feature.get("id"),
        "Source": "NWS API",
        "Event": event,
        "Category": STORM_EVENTS[event],
        "Severity": properties.get("severity"),
        "Certainty": properties.get("certainty"),
        "Urgency": properties.get("urgency"),
        "Sent": properties.get("sent"),
        "Effective": properties.get("effective"),
        "Onset": properties.get("onset"),
        "Ends": properties.get("ends"),
        "Expires": properties.get("expires"),
        "Status": properties.get("status"),
        "Headline": properties.get("headline"),
        "Description": properties.get("description"),
        "Instruction": properties.get("instruction"),
        "Sender": properties.get("senderName"),
        "Retrieved_At": retrieved_at.isoformat(),
        "Message_Type": properties.get("messageType"),
        "References": " ".join(
            str(item["identifier"]) for item in properties.get("references") or [] if item.get("identifier")
        ) or None,
    }


def withdrawn_alerts(frame: pd.DataFrame) -> pd.Series:
    """Cancel messages, and the alerts that a Cancel or Update message replaces.

    A Cancel message repeats the event name and the original end time, so
    without this a cancelled watch stayed "active" until its original end.
    Rows archived before Message_Type existed are recognised by headline."""
    if frame.empty:
        return pd.Series(False, index=frame.index)
    kind = frame["Message_Type"] if "Message_Type" in frame else pd.Series(None, index=frame.index, dtype=object)
    headline = frame["Headline"] if "Headline" in frame else pd.Series(None, index=frame.index, dtype=object)
    cancels = (kind == "Cancel") | headline.astype(str).str.contains(r"has been (?:cancelled|replaced)", regex=True)
    replaced = set()
    if "References" in frame:
        for value in frame.loc[cancels | (kind == "Update"), "References"].dropna():
            replaced.update(str(value).split())
    return cancels | frame["Alert_ID"].isin(replaced)


def _error_text(exc: Exception) -> str:
    """Failure reason for the public status file. str() of a subprocess error
    holds the whole command line, including the station coordinates."""
    if isinstance(exc, subprocess.CalledProcessError):
        return f"National Weather Service request failed (curl exit code {exc.returncode})"
    if isinstance(exc, subprocess.TimeoutExpired):
        return "National Weather Service request timed out"
    return f"National Weather Service update failed ({type(exc).__name__})"


def read_alert_history(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=ALERT_COLUMNS)
    frame = pd.read_csv(path, dtype=str).reindex(columns=ALERT_COLUMNS)
    for column in ("Sent", "Effective", "Onset", "Ends", "Expires", "Retrieved_At"):
        frame[column] = pd.to_datetime(frame[column], errors="coerce", utc=True)
    return frame


def _sync(path) -> None:
    """Force a finished file to disk before it replaces the good copy. Without
    this a power cut or disk fault can leave an empty file under the final name,
    and an empty history stops these products until someone repairs it."""
    descriptor = os.open(path, os.O_RDWR)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def update_alert_history(features: list[dict], path: str | Path, now=None) -> pd.DataFrame:
    """Merge API records atomically, retaining superseded historical alerts."""
    path = Path(path)
    retrieved_at = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    rows = [row for item in features if (row := _alert_row(item, retrieved_at))]
    old = read_alert_history(path)
    incoming = pd.DataFrame(rows, columns=ALERT_COLUMNS)
    combined = pd.concat([old, incoming], ignore_index=True)
    if not combined.empty:
        for column in ("Sent", "Effective", "Onset", "Ends", "Expires", "Retrieved_At"):
            combined[column] = pd.to_datetime(combined[column], errors="coerce", utc=True)
        combined = combined.dropna(subset=["Alert_ID"])
        combined = combined.drop_duplicates("Alert_ID", keep="last")
        combined = combined.sort_values("Sent", na_position="last")
    temporary = path.with_suffix(path.suffix + ".tmp")
    combined.to_csv(temporary, index=False)
    _sync(temporary)
    os.replace(temporary, path)
    return combined


def backfill_iem_warning_archive(base_dir: str | Path, start, end, timeout: int = 30) -> tuple[pd.DataFrame, dict]:
    """One-time import of IEM's archived NWS point-in-polygon warnings."""
    base = Path(base_dir)
    coordinates = load_station_coordinates(base)
    if coordinates is None:
        raise ValueError("Station coordinates are not configured")
    latitude, longitude = coordinates
    query = urlencode({
        "lat": latitude, "lon": longitude,
        "sdate": pd.Timestamp(start).date().isoformat(),
        "edate": pd.Timestamp(end).date().isoformat(),
    })
    url = f"https://mesonet.agron.iastate.edu/json/sbw_by_point.py?{query}"
    result = subprocess.run(
        ["/usr/bin/curl", "--silent", "--show-error", "--fail", "--max-time", str(timeout), url],
        check=True, capture_output=True, text=True, timeout=timeout + 5,
    )
    payload = json.loads(result.stdout)
    retrieved = pd.Timestamp.now(tz="UTC")
    rows = []
    mapping = {"SV": ("Severe Thunderstorm Warning", "severe_thunderstorm_warning"),
               "TO": ("Tornado Warning", "tornado_warning")}
    for item in payload.get("sbws", []):
        if item.get("significance") != "W" or item.get("phenomena") not in mapping:
            continue
        event, category = mapping[item["phenomena"]]
        alert_id = f"IEM-NWS:{item.get('wfo')}:{item.get('phenomena')}:{item.get('eventid')}:{item.get('issue')}"
        rows.append({
            "Alert_ID": alert_id, "Source": "IEM archive of NWS warnings",
            "Event": event, "Category": category, "Severity": "Severe",
            "Certainty": None, "Urgency": None, "Sent": item.get("issue"),
            "Effective": item.get("issue"), "Onset": item.get("issue"),
            "Ends": item.get("expire"), "Expires": item.get("expire"),
            "Status": "Actual", "Headline": item.get("name"),
            "Description": None, "Instruction": None,
            "Sender": f"NWS {item.get('wfo')}", "Retrieved_At": retrieved.isoformat(),
        })
    path = base / "official_storm_alerts.csv"
    old = read_alert_history(path)
    incoming = pd.DataFrame(rows, columns=ALERT_COLUMNS)
    combined = pd.concat([old, incoming], ignore_index=True)
    for column in ("Sent", "Effective", "Onset", "Ends", "Expires", "Retrieved_At"):
        combined[column] = pd.to_datetime(combined[column], errors="coerce", utc=True)
    combined = combined.dropna(subset=["Alert_ID"]).drop_duplicates("Alert_ID", keep="last").sort_values("Sent")
    temporary = path.with_suffix(".csv.tmp")
    combined.to_csv(temporary, index=False)
    os.replace(temporary, path)
    summary = {
        "source": "IEM archive of NWS storm-based warnings", "imported": len(rows),
        "start": str(pd.Timestamp(start).date()), "end": str(pd.Timestamp(end).date()),
        "completed_at": retrieved.isoformat(),
    }
    _status = base / "storm_alerts_backfill.json"
    temporary_status = _status.with_suffix(".json.tmp")
    temporary_status.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(temporary_status, _status)
    return combined, summary


def current_alert_summary(history: pd.DataFrame, now=None) -> dict:
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    frame = history.copy()
    if not frame.empty:
        frame = frame[frame["Category"].isin(TRACKED_CATEGORIES) & ~withdrawn_alerts(frame)]
    if frame.empty:
        active = frame
    else:
        starts = frame["Onset"].fillna(frame["Effective"]).fillna(frame["Sent"])
        ends = frame["Ends"].fillna(frame["Expires"])
        active = frame[(starts <= now) & (ends >= now)]
    records = []
    for _, row in active.iterrows():
        records.append({
            "id": row["Alert_ID"], "event": row["Event"],
            "category": row["Category"], "severity": row["Severity"],
            "headline": row["Headline"],
            "starts": (row["Onset"] if pd.notna(row["Onset"]) else row["Effective"]).isoformat(),
            "ends": (row["Ends"] if pd.notna(row["Ends"]) else row["Expires"]).isoformat(),
        })
    return {"status": "active" if records else "clear", "active": records}


def refresh_official_alerts(base_dir: str | Path, minimum_age_minutes: int = 5) -> tuple[pd.DataFrame, dict]:
    """Refresh when due; on any network error return the durable cache."""
    base = Path(base_dir)
    archive = base / "official_storm_alerts.csv"
    status_path = base / "official_storm_alerts.json"
    coordinates = load_station_coordinates(base)
    history = read_alert_history(archive)
    if coordinates is None:
        return history, {"status": "unconfigured", "active": [], "error": "Station coordinates are not configured"}

    now = pd.Timestamp.now(tz="UTC")
    previous = {}
    if status_path.exists():
        try:
            previous = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
    refreshed_at = pd.to_datetime(previous.get("refreshed_at"), errors="coerce", utc=True)
    due = pd.isna(refreshed_at) or now - refreshed_at >= pd.Timedelta(minutes=minimum_age_minutes)
    error = None
    if due:
        try:
            history = update_alert_history(fetch_nws_alerts(*coordinates), archive, now)
            refreshed_at = now
        except Exception as exc:  # alert service must never stop station processing
            error = _error_text(exc)
    summary = current_alert_summary(history, now)
    if summary["status"] == "clear" and (pd.isna(refreshed_at) or now - refreshed_at > MAX_STATUS_AGE):
        summary["status"] = "unavailable"  # the pages show "Official alert status unavailable"
    summary.update({
        "source": "National Weather Service", "checked_at": now.isoformat(),
        "refreshed_at": None if pd.isna(refreshed_at) else refreshed_at.isoformat(),
        "archive_records": int(len(history)), "error": error,
    })
    temporary = status_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, status_path)
    return history, summary
