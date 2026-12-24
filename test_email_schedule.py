"""Fixed daily send time (patch 03). Server local time is set explicitly."""
import datetime
import os
import tempfile
import time
import unittest
from unittest.mock import patch

import email_alert_system as mail


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.old_tz = os.environ.get("TZ")
        os.environ["TZ"] = "America/Denver"
        time.tzset()

    def tearDown(self):
        os.environ.pop("TZ", None) if self.old_tz is None else os.environ.update(TZ=self.old_tz)
        time.tzset()

    def due(self, now, last_sent):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "last.txt")
            if last_sent:
                with open(path, "w") as handle:
                    handle.write(last_sent)
            moment = datetime.datetime.fromisoformat(now).replace(tzinfo=mail.EMAIL_TZ)
            with patch.object(mail, "LAST_SUMMARY_FILE", path), patch.object(mail, "email_now", lambda: moment):
                return mail.check_daily_summary()[0]

    def test_once_per_eastern_day_after_the_send_hour(self):
        self.assertFalse(self.due("2026-12-24T06:59:00", "2026-12-23T05:10:00"))
        self.assertTrue(self.due("2026-12-24T07:10:00", "2026-12-23T05:10:00"))
        self.assertFalse(self.due("2026-12-24T20:00:00", "2026-12-24T05:10:00"))

    def test_late_start_still_sends_that_day(self):
        self.assertTrue(self.due("2026-12-24T19:00:00", "2026-12-22T05:10:00"))
        self.assertTrue(self.due("2026-12-24T07:00:00", None))

    def test_day_boundary_uses_eastern_time(self):
        # 23:30 Denver on the 23rd is 01:30 Eastern on the 24th.
        self.assertFalse(self.due("2026-12-24T07:10:00", "2026-12-23T23:30:00"))


if __name__ == "__main__":
    unittest.main()
