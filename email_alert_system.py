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
import numpy as np
import pandas as pd
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage

from weather_schema import normalize_environmental_sensor_columns


# --- Configuration ---
# Secrets and private recipient addresses must remain outside the Apache
# document root. Environment variables take precedence over this file.
EMAIL_CONFIG_PATH = "/media/bigdata/.weather_station_email.env"

WEATHER_DATA_PATH         = "/media/bigdata/weather_station/all_data.csv"
WEATHER_CURRENT_DATA_PATH = "/media/bigdata/weather_station/weather_data.csv"
WEATHER_IMAGE_DIR         = "/media/bigdata/weather_station/images/"
ALERT_LOG_PATH            = "/media/bigdata/weather_station/alerts.log"
SUBSCRIBERS_PATH          = "/media/bigdata/.weather_station_private/subscribers.txt"
LAST_SUMMARY_FILE         = "/media/bigdata/weather_station/last_daily_summary.txt"
LAST_STALE_ALERT_FILE     = "/media/bigdata/weather_station/last_stale_alert.txt"

MAX_FILE_AGE_HOURS = 1.0
STALE_ALERT_INTERVAL_HOURS = 5.0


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
Current Time: {recent['Timestamp'].strftime('%Y-%m-%d %H:%M:%S')}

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


# --- Alert Functions ---

def check_weather_data_age():
    """Check if the incoming weather data file is older than MAX_FILE_AGE_HOURS."""
    try:
        if not os.path.exists(WEATHER_CURRENT_DATA_PATH):
            return True, f"WEATHER DATA FILE NOT FOUND: {WEATHER_CURRENT_DATA_PATH} does not exist."
        mod_time = os.path.getmtime(WEATHER_CURRENT_DATA_PATH)
        mod_datetime = datetime.datetime.fromtimestamp(mod_time)
        age_hours = (datetime.datetime.now() - mod_datetime).total_seconds() / 3600
        if age_hours > MAX_FILE_AGE_HOURS:
            return True, (
                f"WEATHER DATA AGE ALERT: data file is {age_hours:.2f} hours old.\n\n"
                f"Last update: {mod_datetime.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"Threshold: {MAX_FILE_AGE_HOURS} hour(s)."
            )
        return False, ""
    except Exception as e:
        return True, f"ERROR checking weather data age: {str(e)}"


def stale_alert_due(now=None):
    """Allow an immediate outage alert, then no more than one every five hours."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    try:
        with open(LAST_STALE_ALERT_FILE) as state_file:
            last_sent = datetime.datetime.fromisoformat(state_file.read().strip())
        if last_sent.tzinfo is None:
            last_sent = last_sent.replace(tzinfo=datetime.timezone.utc)
        return now - last_sent >= datetime.timedelta(hours=STALE_ALERT_INTERVAL_HOURS)
    except (FileNotFoundError, OSError, ValueError):
        return True


def record_stale_alert(now=None):
    now = now or datetime.datetime.now(datetime.timezone.utc)
    temporary = LAST_STALE_ALERT_FILE + ".tmp"
    with open(temporary, "w") as state_file:
        state_file.write(now.isoformat())
    os.replace(temporary, LAST_STALE_ALERT_FILE)


def clear_stale_alert_state():
    """A recovered stream makes the next distinct outage alert immediately."""
    try:
        os.remove(LAST_STALE_ALERT_FILE)
    except FileNotFoundError:
        pass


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
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    status = "SENT" if sent else "FAILED"
    with open(ALERT_LOG_PATH, "a") as f:
        f.write(f"{timestamp} | {alert_type} | {status} | {message.splitlines()[0]}\n")


# --- Main ---

def main():
    print(f"Starting alert check at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    try:
        config = load_email_config()
    except RuntimeError as exc:
        print(f"Email configuration error: {exc}")
        return 1

    sub_emails = get_subscribers(fallback=config["alert_emails"][:1])
    print(f"Total of email subscribers: {len(sub_emails)}")

    # Weather data age alert
    triggered, message = check_weather_data_age()
    if triggered:
        if stale_alert_due():
            print(f"WEATHER DATA AGE ALERT: {message}")
            body = (
                f"WEATHER STATION DATA ALERT\n"
                f"=========================\n\n"
                f"{message}\n\n"
                f"This may indicate the weather station Raspberry Pi has stopped working.\n\n"
                f"Generated at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            )
            results = [
                send_email_with_images(
                    "ALERT: Weather Station Data File Age", body,
                    email_to=addr, config=config,
                )
                for addr in config["alert_emails"]
            ]
            sent = bool(results) and all(results)
            if sent:
                record_stale_alert()
            log_alert("WEATHER_DATA_AGE", message, sent)
        else:
            print(
                f"Weather data remain stale; suppressing repeat alert until "
                f"{STALE_ALERT_INTERVAL_HOURS:g} hours after the previous alert."
            )
    else:
        clear_stale_alert_state()
        print("Weather data file age normal, no alerts.")

    # Daily summary
    triggered, message = check_daily_summary()
    if triggered:
        print("Generating daily summary report...")
        weather_summary = get_weather_summary()
        weather_image = get_latest_image(WEATHER_IMAGE_DIR)
        subject = f"Daily Weather Summary - {datetime.datetime.now().strftime('%Y-%m-%d')}"
        body = (
            f"DAILY SUMMARY REPORT\n"
            f"===================\n"
            f"Generated at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"\n{weather_summary}\n"
        )
        sent = False
        for addr in sub_emails:
            print(addr)
            sent = send_email_with_images(
                subject, body, email_to=addr, config=config,
                image_paths=[weather_image],
            )
        log_alert("DAILY_SUMMARY", message, sent)
        print("Daily summary email sent.")

    print("Alert check completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
