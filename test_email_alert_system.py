import os
import datetime
import tempfile
import unittest
from unittest.mock import mock_open, patch

import email_alert_system


class EmailConfigurationTests(unittest.TestCase):
    def test_missing_private_configuration_fails_closed(self):
        with patch.dict(os.environ, {}, clear=True), patch(
            "builtins.open", side_effect=FileNotFoundError
        ):
            with self.assertRaises(RuntimeError):
                email_alert_system.load_email_config()

    def test_private_configuration_is_loaded_and_recipients_are_normalized(self):
        values = (
            "WEATHER_SMTP_USER=station@example.com\n"
            "WEATHER_SMTP_PASSWORD=new-app-password\n"
            "WEATHER_ALERT_EMAILS=First@Example.com, second@example.com\n"
        )
        with patch.dict(os.environ, {}, clear=True), patch(
            "builtins.open", mock_open(read_data=values)
        ):
            config = email_alert_system.load_email_config()

        self.assertEqual(config["smtp_user"], "station@example.com")
        self.assertEqual(config["smtp_password"], "new-app-password")
        self.assertEqual(
            config["alert_emails"],
            ["first@example.com", "second@example.com"],
        )


class StaleAlertThrottleTests(unittest.TestCase):
    def test_alert_is_immediate_then_throttled_for_five_hours(self):
        start = datetime.datetime(2026, 9, 29, 12, tzinfo=datetime.timezone.utc)
        with tempfile.TemporaryDirectory() as directory, patch.object(
            email_alert_system,
            "LAST_STALE_ALERT_FILE",
            os.path.join(directory, "last-alert.txt"),
        ):
            self.assertTrue(email_alert_system.stale_alert_due(start))
            email_alert_system.record_stale_alert(start)
            self.assertFalse(
                email_alert_system.stale_alert_due(start + datetime.timedelta(hours=4, minutes=59))
            )
            self.assertTrue(
                email_alert_system.stale_alert_due(start + datetime.timedelta(hours=5))
            )

    def test_recovery_resets_throttle_for_the_next_outage(self):
        start = datetime.datetime(2026, 9, 29, 12, tzinfo=datetime.timezone.utc)
        with tempfile.TemporaryDirectory() as directory, patch.object(
            email_alert_system,
            "LAST_STALE_ALERT_FILE",
            os.path.join(directory, "last-alert.txt"),
        ):
            email_alert_system.record_stale_alert(start)
            email_alert_system.clear_stale_alert_state()
            self.assertTrue(
                email_alert_system.stale_alert_due(start + datetime.timedelta(minutes=10))
            )


if __name__ == "__main__":
    unittest.main()
