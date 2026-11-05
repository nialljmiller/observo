#!/usr/bin/env python3
"""
Alert System - Sends email notifications for weather station conditions and daily summaries.

Implemented alerts:
1. Daily summary of weather data with recent images
2. Weather station data file age alert (>1 hour old)
"""

import os
import datetime
import smtplib
import glob
from zoneinfo import ZoneInfo
from email.utils import format_datetime, make_msgid
import numpy as np
import pandas as pd
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage

from weather_schema import normalize_environmental_sensor_columns


# --- Configuration ---
# Secrets and private recipient addresses must remain outside the Apache
# document root. Environment variables take precedence over this file.
EMAIL_CONFIG_PATH = "/media/data4/JBOD_remainder/.weather_station_email.env"

WEATHER_DATA_PATH         = "/media/data/weather_station/all_data.csv"
WEATHER_IMAGE_DIR         = "/media/data/weather_station/images/"
ALERT_LOG_PATH            = "/media/data/weather_station/alerts.log"
SUBSCRIBERS_PATH          = "/media/data4/JBOD_remainder/.weather_station_private/subscribers.txt"
LAST_SUMMARY_FILE         = "/media/data/weather_station/last_daily_summary.txt"

EMAIL_TZ = ZoneInfo("America/New_York")
PREDICTIONS_PATH = "/media/data/weather_station/predictions.csv"


def email_now():
    return datetime.datetime.now(EMAIL_TZ)


def email_timestamp(value):
    return value.astimezone(EMAIL_TZ).strftime("%Y-%m-%d %H:%M:%S %Z (%z)")


def load_email_config():
    """Load private mail settings without providing insecure defaults."""
    file_values = {}
    try:
        with open(EMAIL_CONFIG_PATH) as config_file:
            for raw_line in config_file:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                file_values[key.strip()] = value.strip()
    except FileNotFoundError:
        pass

    def setting(name):
        return os.environ.get(name, file_values.get(name, "")).strip()

    smtp_user = setting("WEATHER_SMTP_USER")
    smtp_password = setting("WEATHER_SMTP_PASSWORD")
    alert_emails = [
        address.strip().lower()
        for address in setting("WEATHER_ALERT_EMAILS").split(",")
        if address.strip()
    ]
    if not smtp_user or not smtp_password or not alert_emails:
        raise RuntimeError(
            f"Email is not configured. Set WEATHER_SMTP_USER, "
            f"WEATHER_SMTP_PASSWORD, and WEATHER_ALERT_EMAILS in {EMAIL_CONFIG_PATH} "
            "or in the process environment."
        )
    return {
        "smtp_user": smtp_user,
        "smtp_password": smtp_password,
        "alert_emails": alert_emails,
    }


def get_subscribers(fallback=None):
    try:
        with open(SUBSCRIBERS_PATH) as f:
            return sorted({line.strip().lower() for line in f if line.strip()})
    except FileNotFoundError:
        return list(fallback or [])


# --- Utility Functions ---

def format_value(value):
    """Format a number for display in the email."""
    if isinstance(value, (int, float, np.number)):
        if float(value).is_integer():
            return str(int(value))
        return f"{float(value):.2f}"
    return str(value)


def get_latest_image(image_dir):
    """Return the most recently modified .jpg in image_dir, or None."""
    try:
        files = glob.glob(os.path.join(image_dir, "*.jpg"))
        return max(files, key=os.path.getmtime) if files else None
    except Exception as e:
        print(f"Error getting latest image: {e}")
        return None


def get_weather_summary():
    """Generate summary of weather station data, gracefully handling offline sensors."""
    try:
        df = pd.read_csv(WEATHER_DATA_PATH)
        df = normalize_environmental_sensor_columns(df)
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce", utc=True)
        df = df.dropna(subset=["Timestamp"])
        df = df.sort_values("Timestamp", ascending=False)
        recent  = df.iloc[0]
        last_24h = df[df["Timestamp"] >= df["Timestamp"].max() - pd.Timedelta(hours=24)]

        def metric(column):
            values = pd.to_numeric(last_24h.get(column), errors="coerce")
            current = pd.to_numeric(pd.Series([recent.get(column)]), errors="coerce").iloc[0]
            return current, values.mean(), values.min(), values.max()

        temp, temp_avg, temp_min, temp_max = metric("Ambient_Temperature_C")
        humidity, humidity_avg, _, _ = metric("Ambient_Humidity_percent")
        pressure, pressure_avg, _, _ = metric("Secondary_Pressure_hPa")
        lux, lux_avg, _, lux_max = metric("Camera_Lux")
        sensor = "BME280" if pd.notna(recent.get("BME280_Pressure_hPa")) else "BME680 (historical)"

        return f"""
WEATHER STATION SUMMARY
======================
Latest observation: {email_timestamp(recent['Timestamp'])}

Ambient Temperature:
  Current: {format_value(temp)}°C ({format_value(temp * 9/5 + 32)}°F)
  24h Max: {format_value(temp_max)}°C
  24h Min: {format_value(temp_min)}°C
  24h Avg: {format_value(temp_avg)}°C

Ambient Humidity:
  Current: {format_value(humidity)}%
  24h Avg: {format_value(humidity_avg)}%

Pressure ({sensor}):
  Current: {format_value(pressure)} hPa
  24h Avg: {format_value(pressure_avg)} hPa

Camera Light:
  Current: {format_value(lux)} lx
  24h Max: {format_value(lux_max)} lx
  24h Avg: {format_value(lux_avg)} lx"""
    except Exception as e:
        return f"Error generating weather summary: {str(e)}"


def get_forecast_summary(now=None):
    """Include the actual calculated forecast, with explicit issue and valid times."""
    now = now or email_now()
    heading = "CALCULATED LOCAL FORECAST\n========================="
    try:
        forecast = pd.read_csv(PREDICTIONS_PATH)
        for column in ("Issued_At", "Timestamp"):
            forecast[column] = pd.to_datetime(forecast[column], errors="coerce", utc=True)
        forecast = forecast.dropna(subset=["Issued_At", "Timestamp"])
        if forecast.empty:
            return heading + "\nForecast not yet available."
        issued = forecast["Issued_At"].max()
        forecast = forecast[forecast["Issued_At"] == issued].sort_values("Timestamp")
        lines = [heading, f"Calculated at: {email_timestamp(issued)}",
                 f"Model: {forecast.iloc[0]['Model']}"]
        future = forecast[forecast["Timestamp"] > now]
        if future.empty:
            lines.append("This forecast has expired; awaiting the next calculation.")
        elif now - issued > datetime.timedelta(hours=1):
            lines.append("This calculation is more than one hour old.")
        lines.append("Forecast time | Temperature | Relative humidity")
        # Show 10 minutes and each hour through the calculated five-hour horizon.
        horizons = pd.to_numeric(forecast["Horizon_Minutes"], errors="coerce")
        rows = forecast[horizons.isin((10, 60, 120, 180, 240, 300))]
        if not future.empty:
            rows = rows[rows["Timestamp"] > now]
            if rows.empty:
                rows = future.tail(1)
        for _, row in rows.iterrows():
            temp = float(row["Predicted_Temperature_C"])
            humidity = float(row["Predicted_Humidity_percent"])
            lines.append(
                f"{email_timestamp(row['Timestamp'])} | "
                f"{temp:.1f}°C / {temp * 9/5 + 32:.1f}°F | {humidity:.1f}%"
            )
        return "\n".join(lines)
    except Exception as exc:
        return heading + f"\nForecast unavailable: {exc}"


def send_daily_summary(config, recipients):
    """Send a summary without reading or changing scheduling state."""
    now = email_now()
    subject = f"Daily Weather Summary - {now.strftime('%Y-%m-%d')}"
    body = (
        "DAILY SUMMARY REPORT\n===================\n"
        f"Generated at: {email_timestamp(now)}\n"
        f"\n{get_weather_summary()}\n\n{get_forecast_summary(now)}\n"
    )
    weather_image = get_latest_image(WEATHER_IMAGE_DIR)
    results = [send_email_with_images(
        subject, body, email_to=addr, config=config, image_paths=[weather_image],
    ) for addr in recipients]
    return bool(results) and all(results)


# --- Daily Summary ---


def check_daily_summary():
    """Return True if no summary has been sent in the last 12-30 hours."""
    now = datetime.datetime.now()
    if os.path.exists(LAST_SUMMARY_FILE):
        try:
            with open(LAST_SUMMARY_FILE) as f:
                last_sent = datetime.datetime.fromisoformat(f.read().strip())
            elapsed = now - last_sent
            if elapsed < datetime.timedelta(hours=np.random.uniform(12, 30)):
                print(f"Skipping daily summary - last one sent {elapsed.total_seconds() / 3600:.1f} hours ago")
                return False, "Daily summary sent recently"
        except Exception as e:
            print(f"Error reading last summary timestamp: {e}")
    try:
        with open(LAST_SUMMARY_FILE, "w") as f:
            f.write(now.isoformat())
    except Exception as e:
        print(f"Error updating last summary timestamp: {e}")
    return True, f"Daily summary report for {now.strftime('%Y-%m-%d')}"


# --- Email / Logging ---

def send_email_with_images(subject, body, email_to, config, image_paths=None):
    """Send a plain-text email with optional image attachments."""
    msg = MIMEMultipart()
    msg["Subject"] = subject
    msg["From"]    = config["smtp_user"]
    msg["To"]      = email_to
    msg["Date"]    = format_datetime(email_now())
    msg["Message-ID"] = make_msgid()
    msg.attach(MIMEText(body, "plain"))

    for img_path in (image_paths or []):
        if img_path and os.path.exists(img_path):
            try:
                with open(img_path, "rb") as f:
                    img = MIMEImage(f.read())
                img.add_header("Content-Disposition", f'attachment; filename="{os.path.basename(img_path)}"')
                msg.attach(img)
            except Exception as e:
                print(f"Error attaching image {img_path}: {e}")

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
            s.login(config["smtp_user"], config["smtp_password"])
            s.send_message(msg)
        return True
    except Exception as e:
        print(f"Failed to send email: {e}")
        return False


def log_alert(alert_type, message, sent):
    timestamp = email_timestamp(email_now())
    status = "SENT" if sent else "FAILED"
    with open(ALERT_LOG_PATH, "a") as f:
        f.write(f"{timestamp} | {alert_type} | {status} | {message.splitlines()[0]}\n")


# --- Main ---

def main():
    print(f"Starting alert check at {email_timestamp(email_now())}")

    try:
        config = load_email_config()
    except RuntimeError as exc:
        print(f"Email configuration error: {exc}")
        return 1

    sub_emails = get_subscribers(fallback=config["alert_emails"][:1])
    print(f"Total of email subscribers: {len(sub_emails)}")

    # Daily summary
    triggered, message = check_daily_summary()
    if triggered:
        print("Generating daily summary report...")
        sent = send_daily_summary(config, sub_emails)
        log_alert("DAILY_SUMMARY", message, sent)
        print("Daily summary email sent.")

    print("Alert check completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
