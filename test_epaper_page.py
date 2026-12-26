import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import epaper_page as page

TZ = ZoneInfo("America/New_York")
LAST = pd.Timestamp("2026-12-25T18:00:00Z")
COLOURS = {page.BLACK, page.WHITE, page.RED, page.BLUE, page.YELLOW, page.GREEN}


def weather(offset=0.0):
    times = pd.date_range(end=LAST, periods=26 * 120, freq="30s")
    wave = np.sin(np.linspace(0, 6, len(times)))
    return pd.DataFrame({"Timestamp": times, "Ambient_Temperature_C": 8 + 5 * wave + offset,
                         "Ambient_Humidity_percent": 55 + 20 * wave, "Secondary_Pressure_hPa": np.linspace(1015, 1005, len(times))})


def forecast(offset=0.0):
    minutes = np.arange(5, 305, 5)
    return pd.DataFrame({"Timestamp": LAST + pd.to_timedelta(minutes, unit="min"), "Horizon_Minutes": minutes,
                         "Predicted_Temperature_C": 7 - minutes / 60 + offset, "Temperature_Lower_C": 6 - minutes / 40 + offset,
                         "Temperature_Upper_C": 8 - minutes / 90 + offset, "Predicted_Humidity_percent": 60.0})


class EpaperPageTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        (self.base / "config").mkdir()
        (self.base / "config" / "storm_alerts.json").write_text('{"latitude": 40.0, "longitude": -75.0}')

    def draw(self, data, predictions, late=timedelta(0)):
        image = page.draw_page(page.collect(data, predictions, self.base, TZ), LAST.to_pydatetime() + late, TZ)
        self.assertEqual(image.size, (800, 480))
        self.assertLessEqual({c for _, c in image.getcolors(100000)}, COLOURS)
        return image

    def test_values(self):
        data = weather()
        d = page.collect(data, forecast(), self.base, TZ)
        self.assertAlmostEqual(d["t"], data["Ambient_Temperature_C"].tail(3).mean())
        self.assertLess(d["dp"], -1)
        self.assertEqual([f[1] for f in d["fc"]][-1], 300)

    def test_uses_all_six_colours(self):
        stamp = LAST.isoformat()
        (self.base / "rain_evidence.json").write_text(json.dumps({"timestamp": stamp, "level": "dry"}))
        self.assertEqual({c for _, c in self.draw(weather(), forecast()).getcolors(100000)}, COLOURS)

    def test_awkward_inputs(self):
        stamp = LAST.isoformat()
        (self.base / "storm_warning.json").write_text(json.dumps({"timestamp": stamp, "level": "rapid_deterioration"}))
        (self.base / "official_storm_alerts.json").write_text(json.dumps(
            {"checked_at": stamp, "active": [{"event": "Severe Thunderstorm Warning"}, {"event": "Flood Watch"}]}))
        self.draw(weather(-25), forecast(-25))
        (self.base / "rain_evidence.json").write_text("not json")
        self.draw(weather(30), pd.DataFrame(columns=["Timestamp", "Predicted_Temperature_C"]))
        empty = weather()
        empty[["Ambient_Temperature_C", "Ambient_Humidity_percent", "Secondary_Pressure_hPa"]] = np.nan
        self.draw(empty, None)
        (self.base / "config" / "storm_alerts.json").unlink()
        self.draw(weather(), forecast())

    def test_old_data_turns_the_header_red(self):
        self.assertEqual(self.draw(weather(), forecast()).getpixel((400, 5)), page.BLACK)
        self.assertEqual(self.draw(weather(), forecast(), timedelta(hours=1)).getpixel((400, 5)), page.RED)

    def add_photo(self, name="20261225_175500.jpg", size=(4056, 3040), colour=(120, 90, 60)):
        (self.base / "images").mkdir(exist_ok=True)
        page.Image.new("RGB", size, colour).save(self.base / "images" / name)

    def test_photo_page(self):
        self.assertIsNone(page.newest_photo(self.base))
        self.add_photo("20261225_170000.jpg", colour=(0, 0, 200))
        self.add_photo()
        (self.base / "images" / "20261225_175900.jpg").write_bytes(b"half an upload")
        (self.base / "images" / "latest.jpg").write_bytes(b"not a capture")
        photo = page.newest_photo(self.base)            # the unreadable newest file is passed over
        self.assertEqual(photo[0], datetime(2026, 12, 25, 17, 55, tzinfo=timezone.utc))
        now = LAST.to_pydatetime()
        for data, predictions in ((weather(), forecast()), (weather(-25), forecast(-25)), (weather(30), None)):
            image = page.draw_photo_page(page.collect(data, predictions, self.base, TZ), photo, now, TZ)
            self.assertEqual(image.size, (800, 480))
            self.assertLessEqual({c for _, c in image.crop((640, 0, 800, 480)).getcolors()}, COLOURS)
            self.assertEqual(image.getpixel((639, 479)), photo[1].getpixel((639, 479)))
            self.assertEqual(image.getpixel((795, 3)), page.BLACK)
        old = page.draw_photo_page(page.collect(weather(), None, self.base, TZ), photo, now + timedelta(minutes=16), TZ)
        self.assertEqual(old.getpixel((795, 3)), page.RED)

    def add_animal(self, name="20261225_060000.jpg", **changes):
        self.add_photo(name)
        (self.base / "images" / "birds").mkdir(exist_ok=True)
        record = {"filename": name, "timestamp": "2026-12-25T06:00:00+00:00",
                  "detections": [{"species": "animal", "detector_confidence": .6, "box": [10, 10, 60, 60]},
                                 {"species": "eastern_gray_squirrel", "detector_confidence": .9, "box": [2028, 1520, 2128, 1620]}]}
        (self.base / "images" / "birds" / "latest_detection.json").write_text(json.dumps({**record, **changes}))

    def test_animal_photo(self):
        now = LAST.to_pydatetime()                      # 18:00, twelve hours after the animal
        self.assertIsNone(page.animal_photo(self.base, now))
        self.add_animal()
        taken, picture, name = page.animal_photo(self.base, now)
        self.assertEqual((name, taken.hour), ("Eastern gray squirrel", 6))
        self.assertEqual(picture.getpixel((316, 245)), page.RED)
        self.assertEqual(picture.getpixel((317, 217)), page.RED)                    # the name tag above it
        self.assertNotIn(picture.getpixel((328, 248)), (page.RED, page.WHITE))     # the animal stays visible
        image = page.draw_photo_page(page.collect(weather(), forecast(), self.base, TZ), (taken, picture, name), now, TZ)
        self.assertEqual(image.getpixel((797, 3)), page.GREEN)
        self.assertLessEqual({c for _, c in image.crop((640, 0, 800, 480)).getcolors()}, COLOURS)
        self.assertIsNotNone(page.animal_photo(self.base, now + timedelta(hours=12)))
        self.assertIsNone(page.animal_photo(self.base, now + timedelta(hours=12, minutes=1)))
        for broken in ({"filename": "gone.jpg"}, {"detections": []}, {"detections": [{"box": None}]}, {"timestamp": "?"}):
            self.add_animal(**broken)
            self.assertIsNone(page.animal_photo(self.base, now))

    def test_animal_takes_every_other_photo_page(self):
        start, count = LAST.timestamp(), iter(range(100))

        def pages(number):
            shown = []
            for _ in range(number):
                self.assertTrue(page.update_epaper(weather(), None, self.base, TZ, start + 900 * next(count), lambda png: "ok"))
                state = json.loads((self.base / page.STATE_FILE).read_text())
                shown.append("A" if state["page"] == "weather" else {"newest": "B1", "animal": "B2"}[state["last_photo"]])
            return shown

        self.add_photo()
        self.assertEqual(pages(4), ["A", "B1", "A", "B1"])
        self.add_animal()
        self.assertEqual(pages(8), ["A", "B2", "A", "B1"] * 2)
        self.add_animal(timestamp="2026-12-20T06:00:00+00:00")
        self.assertEqual(pages(4), ["A", "B1"] * 2)

    def test_quarter_hours_alternate_and_failures_are_retried(self):
        sent = []
        start = datetime(2026, 12, 25, 18, 1, tzinfo=timezone.utc).timestamp()
        run = lambda minutes, send: page.update_epaper(weather(), forecast(), self.base, TZ, start + 60 * minutes, send)
        shown = lambda: json.loads((self.base / page.STATE_FILE).read_text())["page"]

        def unreachable(png):
            raise OSError("display is off")

        with self.assertRaises(OSError):
            run(0, unreachable)
        self.assertTrue(run(6, sent.append))
        self.assertEqual(shown(), "weather")
        self.assertFalse(run(12, sent.append))
        self.assertTrue(run(15, sent.append))
        self.assertEqual(shown(), "weather")            # no photo yet
        self.add_photo()
        with self.assertRaises(OSError):
            run(30, unreachable)
        self.assertTrue(run(43, sent.append))
        self.assertEqual(shown(), "photo")
        self.assertFalse(run(44.5, sent.append))        # a new quarter hour, but too soon after the last
        self.assertTrue(run(50, sent.append))
        self.assertEqual(shown(), "weather")
        self.assertEqual(len(sent), 4)
        self.assertTrue(sent[0].startswith(b"\x89PNG"))

    def test_watchdog_check_sends_only_when_uploads_stop(self):
        upload = self.base / page.UPLOAD_FILE
        weather().to_csv(upload, index=False)
        forecast().to_csv(self.base / "predictions.csv", index=False)
        os.utime(upload, (LAST.timestamp(),) * 2)
        sent = []
        check = lambda minutes: page.update_if_stale(self.base, TZ, LAST.timestamp() + 60 * minutes, sent.append)
        self.assertFalse(check(10))
        self.assertTrue(check(31))
        self.assertFalse(check(36))
        self.assertTrue(check(46))
        self.assertEqual(page.Image.open(page.io.BytesIO(sent[0])).getpixel((400, 5)), page.RED)


if __name__ == "__main__":
    unittest.main()
