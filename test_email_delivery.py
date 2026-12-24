"""Failure handling and content of the daily summary. No mail is sent: SMTP is mocked."""
import datetime
import os
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import email_alert_system as mail

CONFIG = {"smtp_user": "s@example.com", "smtp_password": "x", "alert_emails": ["a@example.com"]}


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.state = os.path.join(folder.name, "last.txt")
        self.log = os.path.join(folder.name, "alerts.log")
        with open(self.state, "w") as handle:
            handle.write("2026-01-01T00:00:00")
        for name, value in {
            "LAST_SUMMARY_FILE": self.state, "ALERT_LOG_PATH": self.log,
            "load_email_config": lambda: CONFIG,
            "get_subscribers": lambda fallback=None: ["a@example.com", "b@example.com"],
            "get_weather_summary": lambda: "observations",
            "get_forecast_summary": lambda now=None: "forecast",
            "get_latest_image": lambda folder: None,
            # Midday Eastern, so the tests also hold with a fixed send hour.
            "email_now": lambda: datetime.datetime(2026, 12, 24, 12, tzinfo=mail.EMAIL_TZ),
        }.items():
            patcher = patch.object(mail, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        sleeper = patch.object(mail.time, "sleep")
        self.sleep = sleeper.start()
        self.addCleanup(sleeper.stop)

    def run_main(self, outcomes):
        """outcomes: address -> list of results, one per attempt."""
        self.sent = []

        def fake(subject, body, email_to, config, image_paths=None):
            self.sent.append(email_to)
            return outcomes[email_to].pop(0)

        with patch.object(mail, "send_email_with_images", side_effect=fake):
            self.assertEqual(mail.main(), 0)
        with open(self.state) as state:
            return state.read()

    def test_success_records_time_and_sends_once_each(self):
        state = self.run_main({"a@example.com": [True], "b@example.com": [True]})
        self.assertNotEqual(state, "2026-01-01T00:00:00")
        self.assertEqual(len(self.sent), 2)
        with open(self.log) as log:
            self.assertIn("| SENT |", log.read())

    def test_partial_failure_retries_only_the_failed_recipient(self):
        state = self.run_main({"a@example.com": [True], "b@example.com": [False, True]})
        self.assertEqual(self.sent, ["a@example.com", "b@example.com", "b@example.com"])
        self.assertNotEqual(state, "2026-01-01T00:00:00")

    def test_permanent_partial_failure_is_logged_without_an_address(self):
        state = self.run_main({"a@example.com": [True], "b@example.com": [False] * 3})
        self.assertNotEqual(state, "2026-01-01T00:00:00")
        with open(self.log) as log:
            text = log.read()
        self.assertIn("| FAILED |", text)
        self.assertIn("1 of 2 recipients failed", text)
        self.assertNotIn("@", text)

    def test_total_failure_restores_the_schedule_for_the_next_hourly_run(self):
        state = self.run_main({"a@example.com": [False], "b@example.com": [False]})
        self.assertEqual(state, "2026-01-01T00:00:00")
        self.assertEqual(len(self.sent), 2)

    def test_unwritable_state_file_sends_nothing(self):
        with patch.object(mail, "LAST_SUMMARY_FILE", os.path.join(self.state, "impossible")):
            self.run_main({"a@example.com": [], "b@example.com": []})
        self.assertEqual(self.sent, [])


class SmtpTests(unittest.TestCase):
    def test_connection_has_a_timeout_and_errors_return_false(self):
        with patch.object(mail.smtplib, "SMTP_SSL", side_effect=TimeoutError("slow")) as smtp:
            self.assertFalse(mail.send_email_with_images("s", "b", "a@example.com", CONFIG))
        self.assertEqual(smtp.call_args.kwargs["timeout"], mail.SMTP_TIMEOUT_SECONDS)


class ContentTests(unittest.TestCase):
    def summary(self, age, **values):
        row = {"Timestamp": (pd.Timestamp.now(tz="UTC") - age).isoformat(),
               "Ambient_Temperature_C": 20.0, "Ambient_Humidity_percent": 50.0,
               "BME280_Temperature_C": 20.0, "BME280_Humidity_percent": 50.0,
               "BME280_Pressure_hPa": 990.0, "BME280_Altitude_m": 100.0, "Camera_Lux": 10.5}
        row.update(values)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "data.csv")
            pd.DataFrame([row]).to_csv(path, index=False)
            with patch.object(mail, "WEATHER_DATA_PATH", path):
                return mail.get_weather_summary()

    def test_normal_reading_has_no_notice(self):
        text = self.summary(pd.Timedelta(minutes=5))
        self.assertIn("20°C (68°F)", text)
        self.assertIn("Pressure (BME280)", text)
        self.assertNotIn("NOTE", text)

    def test_missing_sensors_read_unavailable(self):
        text = self.summary(pd.Timedelta(minutes=5), BME280_Pressure_hPa=None, Ambient_Temperature_C=None)
        self.assertNotIn("nan", text)
        self.assertIn("Current: unavailable", text)
        self.assertNotIn("BME680", text)

    def test_old_data_is_marked(self):
        self.assertIn("no new data for 96.0 hours", self.summary(pd.Timedelta(days=4)))


if __name__ == "__main__":
    unittest.main()
