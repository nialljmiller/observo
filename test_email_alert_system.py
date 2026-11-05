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


class EmailContentTests(unittest.TestCase):
    def test_eastern_timezone_handles_summer_and_winter(self):
        for month, expected in ((7, '08:00:00 EDT (-0400)'), (1, '07:00:00 EST (-0500)')):
            timestamp = datetime.datetime(2026, month, 1, 12, tzinfo=datetime.timezone.utc)
            self.assertIn(expected, email_alert_system.email_timestamp(timestamp))

    def test_forecast_displays_calculated_values_in_eastern_time(self):
        data = ('Issued_At,Timestamp,Horizon_Minutes,Predicted_Temperature_C,Predicted_Humidity_percent,Model\n'
                '2026-10-09T20:00:00Z,2026-10-09T21:00:00Z,60,20,55,ridge\n')
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'predictions.csv')
            with open(path, 'w') as handle:
                handle.write(data)
            with patch.object(email_alert_system, 'PREDICTIONS_PATH', path):
                body = email_alert_system.get_forecast_summary(datetime.datetime(2026, 10, 9, 20, tzinfo=datetime.timezone.utc))
                self.assertIn('17:00:00 EDT (-0400)', body)
                self.assertIn('20.0°C / 68.0°F | 55.0%', body)
                self.assertIn('Model: ridge', body)
                expired = email_alert_system.get_forecast_summary(datetime.datetime(2026, 10, 9, 22, tzinfo=datetime.timezone.utc))
                self.assertIn('expired', expired)

    def test_manual_summary_does_not_change_schedule_state(self):
        with patch.object(email_alert_system, 'get_weather_summary', return_value='observations'), patch.object(
            email_alert_system, 'get_forecast_summary', return_value='calculated forecast'
        ), patch.object(email_alert_system, 'get_latest_image', return_value=None), patch.object(
            email_alert_system, 'send_email_with_images', return_value=True
        ) as send, patch.object(email_alert_system, 'check_daily_summary') as schedule:
            self.assertTrue(email_alert_system.send_daily_summary({}, ['test@example.com']))
            schedule.assert_not_called()
            self.assertIn('calculated forecast', send.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
