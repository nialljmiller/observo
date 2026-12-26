#!/usr/bin/env python3
"""Weather page for the six-colour ePaper display (800x480) on the home network.

server_weather_processing.py calls update_epaper() on every run; a page is
sent once per quarter hour (UPDATE_SECONDS), alternating between the weather
page and a camera photo with the main values. The photo is the newest one; if an
animal was detected in the last 24 hours, every other photo is the latest one
with an animal, boxed and named. A display that is off or
unreachable is tried again on the next run and never affects other products.

Processing runs only when new data arrives, so server_watchdog.py also calls
"epaper_page.py --if-stale" regularly. It does nothing while uploads arrive;
once they stop it keeps sending the page, whose header then turns red.

Colours: red = temperature, blue = humidity, yellow = forecast, green = all
clear. Current values follow small_summary.html: the mean of Ambient_* over the
last minute, uncorrected.

By hand, from the uploaded files:
  python epaper_page.py --out page.png      draw only (--photo or --animal for those pages)
  python epaper_page.py --send              draw and send now
  python epaper_page.py --if-stale          what the watchdog runs
"""

import argparse
import io
import json
import logging
import math
import os
import re
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from storm_alerts import load_station_coordinates

DISPLAY_URL = os.environ.get("EPAPER_URL", "http://epaper.local")
UPDATE_SECONDS = 15 * 60
MINIMUM_GAP_SECONDS = 180      # the panel maker advises at least this between refreshes
SEND_TIMEOUT_SECONDS = 30
PAGE_FILE = "epaper_page.png"
STATE_FILE = ".epaper_state.json"
UPLOAD_FILE = "weather_data.csv"
PHOTO_NAME = re.compile(r"\d{8}_\d{6}\.jpg")     # capture time in UTC

PAST_HOURS = 24
STALE_AFTER = timedelta(minutes=20)
ANIMAL_MAX_AGE = timedelta(hours=24)
FORECAST_HORIZONS = (60, 180, 300)
BLACK, WHITE, RED = (0, 0, 0), (255, 255, 255), (255, 0, 0)
BLUE, YELLOW, GREEN = (0, 0, 255), (255, 255, 0), (0, 255, 0)

_DEJAVU = "DejaVuSans-Bold.ttf"
_FONTS = {False: ("/usr/share/fonts/open-sans/OpenSans-Semibold.ttf", _DEJAVU),
          True: ("/usr/share/fonts/open-sans/OpenSans-ExtraBold.ttf", _DEJAVU)}


@lru_cache(maxsize=None)
def _font(size, heavy=False):
    for path in _FONTS[heavy]:
        if path == _DEJAVU:
            import matplotlib
            path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / _DEJAVU
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            continue
    raise OSError("no usable font for the ePaper page")


# ---------- data ----------
def _when(value):
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return stamp.to_pydatetime()


def _number(value):
    value = pd.to_numeric(value, errors="coerce")
    return float(value) if pd.notna(value) and math.isfinite(value) else None


def _dew_point(temp_c, humidity):
    """Magnus dew point, as in server_weather_processing.calculate_dew_point."""
    if temp_c is None or not humidity or humidity <= 0:
        return None
    g = math.log(humidity / 100) + 17.625 * temp_c / (243.04 + temp_c)
    return 243.04 * g / (17.625 - g)


def _read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _forecast(predictions, last):
    needed = {"Timestamp", "Horizon_Minutes", "Predicted_Temperature_C"}
    if predictions is None or predictions.empty or not needed <= set(predictions.columns):
        return []
    rows = []
    for row in predictions.to_dict("records"):
        temperature, horizon = _number(row["Predicted_Temperature_C"]), _number(row["Horizon_Minutes"])
        target = _when(row["Timestamp"])
        if temperature is None or horizon is None or target <= last - timedelta(minutes=10):
            continue
        rows.append((target, int(horizon), temperature, _number(row.get("Temperature_Lower_C")),
                     _number(row.get("Temperature_Upper_C")), _number(row.get("Predicted_Humidity_percent"))))
    return sorted(rows)


def collect(data, predictions, base_dir, tz):
    """Everything the page shows, from the loaded weather data and the products beside it."""
    base = Path(base_dir)
    pressure = next((c for c in ("Secondary_Pressure_hPa", "BME280_Pressure_hPa") if c in data), None)
    stamps = pd.to_datetime(data["Timestamp"], utc=True)
    recent = pd.DataFrame({
        "time": stamps,
        "temperature": pd.to_numeric(data["Ambient_Temperature_C"], errors="coerce"),
        "humidity": pd.to_numeric(data["Ambient_Humidity_percent"], errors="coerce"),
        "pressure": pd.to_numeric(data[pressure], errors="coerce") if pressure else float("nan"),
    })[stamps >= stamps.max() - pd.Timedelta(hours=PAST_HOURS + 1)].sort_values("time")
    if recent.empty:
        raise ValueError("no weather data to show")
    last = recent["time"].iloc[-1]
    since = lambda **age: recent[recent["time"] >= last - pd.Timedelta(**age)]
    five = recent.set_index("time").resample("5min").mean()
    series = [(t.to_pydatetime() + timedelta(seconds=150), *(_number(v) for v in row))
              for t, row in zip(five.index, five.to_numpy())]
    midnight = last.tz_convert(tz).normalize()
    today = [s[1] for s in series if s[0] >= midnight and s[1] is not None]
    now_pressure = _number(since(minutes=5)["pressure"].mean())
    earlier = recent[(recent["time"] - (last - pd.Timedelta(hours=3))).abs() <= pd.Timedelta(minutes=5)]
    then_pressure = _number(earlier["pressure"].mean())
    last = last.to_pydatetime()
    return {
        "last": last, "series": series,
        "t": _number(since(minutes=1)["temperature"].mean()), "rh": _number(since(minutes=1)["humidity"].mean()),
        "hi": max(today, default=None), "lo": min(today, default=None),
        "p": now_pressure, "dp": None if None in (now_pressure, then_pressure) else now_pressure - then_pressure,
        "fc": _forecast(predictions, last),
        "rain": _read_json(base / "rain_evidence.json"), "storm": _read_json(base / "storm_warning.json"),
        "nws": _read_json(base / "official_storm_alerts.json"),
        "coordinates": load_station_coordinates(base),
    }


def _sun_times(day, latitude, longitude):
    """Sunrise and sunset, NOAA approximate equations (good to a few minutes)."""
    g = 2 * math.pi * (day.timetuple().tm_yday - 0.5) / 365
    eq = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    dec = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
           + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    phi = math.radians(latitude)
    half = math.degrees(math.acos(math.cos(math.radians(90.833)) / (math.cos(phi) * math.cos(dec)) - math.tan(phi) * math.tan(dec))) / 15
    noon = 12 - eq / 60 - longitude / 15
    base = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    return [base + timedelta(hours=noon + s * half) for s in (-1, 1)]


# ---------- drawing ----------
def _clock(t, tz):
    return t.astimezone(tz).strftime("%I:%M %p").lstrip("0").lower()


def _deg(v, places=0):
    if v is None:
        return "–"
    s = f"{v:.{places}f}"
    return (s[1:] if float(s) == 0 and s[0] == "-" else s).replace("-", "−") + "°"


def draw_page(d, now, tz):
    """The page as a PIL image in pure panel colours. ``d`` comes from collect()."""
    im = Image.new("RGB", (800, 480), WHITE)
    g = ImageDraw.Draw(im)
    g.fontmode = "1"                                 # no grey edges: only the six real colours
    text = lambda x, y, s, size, fill=BLACK, anchor="ls", heavy=False: g.text((x, y), s, fill=fill, font=_font(size, heavy), anchor=anchor)

    # header
    old = now - d["last"] > STALE_AFTER
    g.rectangle((0, 0, 799, 39), fill=RED if old else BLACK)
    loc = d["last"].astimezone(tz)
    text(12, 28, now.astimezone(tz).strftime("%A %-d %B"), 23, WHITE, heavy=True)
    text(788, 28, (f"NO NEW DATA SINCE {loc.strftime('%a')} {_clock(loc, tz)}" if old else f"Updated {_clock(loc, tz)}"), 19, WHITE, "rs")

    # temperature
    g.rectangle((8, 48, 293, 177), fill=RED)
    text(20, 70, "Temperature", 18, WHITE)
    big = _deg(d["t"], 1)
    size = 88 if len(big) < 5 else 68 if len(big) < 6 else 58
    text(16, 164, big, size, WHITE, heavy=True)
    if d["t"] is not None:
        text(18 + _font(size, True).getlength(big), 164 - size * 0.42, "C", size // 4, WHITE, heavy=True)
    if d["t"] is not None:
        text(284, 70, f"{_deg(d['t'] * 9 / 5 + 32)}F", 22, WHITE, "rs", True)
    text(284, 140, f"High {_deg(d['hi'])}", 18, WHITE, "rs")
    text(284, 164, f"Low {_deg(d['lo'])}", 18, WHITE, "rs")

    # forecast
    g.rectangle((301, 48, 531, 177), fill=YELLOW)
    text(313, 70, "Forecast", 18)
    rows = [f for h in FORECAST_HORIZONS for f in d["fc"] if f[1] == h]
    if not rows:
        text(313, 120, "Not available", 20)
    for i, f in enumerate(rows):
        y = 101 + i * 33
        text(313, y, _clock(f[0], tz), 19)
        text(521, y + 2, _deg(f[2]), 31, anchor="rs", heavy=True)
        text(511 - _font(31, True).getlength(_deg(f[2])), y, f"±{(f[4] - f[3]) / 2:.0f}°" if f[3] is not None and f[4] is not None else "", 15, anchor="rs")

    # humidity
    g.rectangle((539, 48, 791, 177), fill=BLUE)
    text(551, 70, "Humidity", 18, WHITE)
    text(549, 142, "–" if d["rh"] is None else f"{d['rh']:.0f}%", 66, WHITE, heavy=True)
    text(551, 167, f"Dew point {_deg(_dew_point(d['t'], d['rh']))}", 18, WHITE)

    # charts: 24 h of readings, then the forecast, on one time axis
    X0, X1 = 50, 790
    t0, t1 = d["last"] - timedelta(hours=PAST_HOURS), max([d["last"] + timedelta(hours=5)] + [f[0] for f in d["fc"]])
    px = lambda t: X0 + (X1 - X0) * ((t - t0) / (t1 - t0))
    xn = round(px(d["last"]))
    past = [s for s in d["series"] if s[0] >= t0]

    def panel(top, bottom, values, step_choices, colour, name, limits=None):
        lo, hi = limits or (min(values), max(values))
        step = next((s for s in step_choices if (hi - lo) / s <= (3.6 if limits is None else 2)), step_choices[-1])
        lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
        hi = hi if hi > lo else lo + step
        py = lambda v: bottom - (bottom - top) * (min(max(v, lo), hi) - lo) / (hi - lo)
        if d["fc"]:
            g.rectangle((xn, top, X1, bottom), fill=YELLOW)
        return lo, hi, step, py

    def grid(lo, hi, step, py, unit):
        v = lo
        while v <= hi + 1e-9:
            y = round(py(v))
            for x in range(X0, X1 + 1, 4):
                g.point((x, y), fill=BLACK)
            text(X0 - 6, y, f"{v:.0f}{unit}".replace("-", "−"), 14, anchor="rm")
            v += step

    def line(points, py, colour, width=3):
        run = []
        for t, v in points + [(None, None)]:
            if v is None or (run and t - run[-1][2] > timedelta(minutes=30)):
                if len(run) > 1:
                    g.line([p[:2] for p in run], fill=colour, width=width, joint="curve")
                run = []
            if v is not None:
                run.append((px(t), py(v), t))

    def dashes(points, py, colour):
        for i in range(0, len(points) - 1, 4):
            seg = points[i:i + 3]
            g.line([(px(t), py(v)) for t, v in seg], fill=colour, width=4)

    temps = [s[1] for s in past if s[1] is not None] + [v for f in d["fc"] for v in f[2:5] if v is not None]
    if temps:
        a = panel(206, 316, temps, (1, 2, 5, 10, 20), RED, "Temperature")
        band = [f for f in d["fc"] if f[3] is not None and f[4] is not None]
        mask = Image.new("1", im.size)
        if len(band) > 1:
            ImageDraw.Draw(mask).polygon([(px(f[0]), a[3](f[4])) for f in band] + [(px(f[0]), a[3](f[3])) for f in band[::-1]], fill=1)
            m, p = mask.load(), im.load()
            for y in range(206, 317):
                for x in range(xn + 1, X1 + 1):
                    if m[x, y] and x % 3 == 0 and (y + x // 3 % 2) % 2 == 0:
                        p[x, y] = RED
        grid(*a[:3], a[3], "°")
        line([(s[0], s[1]) for s in past], a[3], RED)
        dashes([(f[0], f[2]) for f in d["fc"]], a[3], RED)
    text(X0, 200, "Temperature, last 24 hours", 15)
    if d["fc"]:
        text(X1, 200, "next 5 hours", 15, anchor="rs")
    b = panel(340, 382, [0, 100], (50,), BLUE, "Humidity", (0, 100))
    grid(*b[:3], b[3], "%")
    line([(s[0], s[2]) for s in past], b[3], BLUE)
    dashes([(f[0], f[5]) for f in d["fc"] if f[5] is not None], b[3], BLUE)
    text(X0, 334, "Humidity", 15)
    g.line((xn, 206, xn, 316), fill=BLACK, width=2)
    g.line((xn, 340, xn, 382), fill=BLACK, width=2)
    tick = t0.astimezone(tz).replace(minute=0, second=0, microsecond=0)
    while tick <= t1:
        if tick >= t0 and tick.hour % 3 == 0 and 65 < px(tick) < X1 - 14:
            x = round(px(tick))
            g.line((x, 382, x, 386), fill=BLACK)
            text(x, 400, "midnight" if tick.hour == 0 else "noon" if tick.hour == 12 else tick.strftime("%I %p").lstrip("0").lower(), 14, anchor="ms")
        tick = (tick.astimezone(timezone.utc) + timedelta(hours=1)).astimezone(tz)

    # bottom row
    def cell(i, title, value, fill=None, size=21):
        x = 8 + i * 158
        ink = WHITE if fill in (GREEN, RED, BLUE, BLACK) else BLACK
        g.rectangle((x, 410, x + 151, 471), fill=fill or WHITE, outline=BLACK if fill in (None, YELLOW) else None, width=2)
        text(x + 10, 430, title, 15, ink)
        if _font(size, True).getlength(value) > 132:      # long alert names: up to three small lines
            lines = [""]
            for word in value.split():
                if _font(12, True).getlength(f"{lines[-1]} {word}") > 134 and lines[-1]:
                    lines.append("")
                lines[-1] = f"{lines[-1]} {word}".strip()
            for n, part in enumerate(lines[:3]):
                text(x + 10, 443 + n * 12, part, 12, ink, heavy=True)
        else:
            text(x + 10, 459, value, size, ink, heavy=True)

    dp = d["dp"]
    cell(0, "Pressure, hPa" if dp is None else "Pressure " + ("rising" if dp >= 1 else "falling" if dp <= -1 else "steady"),
         "–" if d["p"] is None else f"{d['p']:.0f} hPa")
    if d["coordinates"]:
        rise, sets = _sun_times(loc.date(), *d["coordinates"])
        cell(1, f"Sunrise {_clock(rise, tz)}", f"Set {_clock(sets, tz)}")
    else:
        cell(1, "Sunset", "No location")
    fresh = lambda j, key: bool(j.get(key)) and now - _when(j[key]) < timedelta(hours=1)
    rain = d["rain"].get("level", "unknown") if fresh(d["rain"], "timestamp") else "unknown"
    cell(2, "Rain signal", {"dry": "Dry", "damp": "Humid", "possible": "Possible", "likely": "Likely"}.get(rain, "No data"),
         {"dry": GREEN, "damp": YELLOW, "possible": BLUE, "likely": BLUE}.get(rain))
    storm = d["storm"].get("level", "unknown") if fresh(d["storm"], "timestamp") else "unknown"
    cell(3, "Storm signal", "No data" if storm == "unknown" else "Quiet" if storm == "normal" else
         {"watch": "Watch", "elevated": "Elevated", "possible_storm": "Possible", "rapid_deterioration": "Worsening"}.get(storm, storm),
         None if storm == "unknown" else GREEN if storm == "normal" else YELLOW if storm == "watch" else RED)
    active = d["nws"].get("active") or []
    name = next((str(a.get("event") or a.get("headline") or "Active") for a in active if isinstance(a, dict)), "Active")
    ok = fresh(d["nws"], "checked_at") and not d["nws"].get("error")
    cell(4, "Weather alerts" if len(active) < 2 else f"{len(active)} weather alerts", name if active else "None" if ok else "No data",
         RED if active else GREEN if ok else None)
    return im


def _open_photo(path):
    """The photo at 640x480, prepared for the panel, and its original size."""
    with Image.open(path) as source:
        size = source.size
        source.draft("RGB", (1280, 960))
        photo = ImageOps.fit(source.convert("RGB"), (640, 480), Image.Resampling.LANCZOS)
    # Six colours swallow faint detail, so stretch the contrast and sharpen.
    photo = ImageOps.autocontrast(photo, cutoff=1, preserve_tone=True)
    return photo.filter(ImageFilter.UnsharpMask(2, 150, 2)), size


def newest_photo(base_dir):
    """(capture time, image, None) of the newest readable camera photo, or None."""
    folder = Path(base_dir) / "images"
    try:
        names = sorted(filter(PHOTO_NAME.fullmatch, os.listdir(folder)))[-3:]
    except OSError:
        return None
    for name in reversed(names):
        try:
            taken = datetime.strptime(name[:15], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
            return taken, _open_photo(folder / name)[0], None
        except (OSError, ValueError) as exc:
            logging.warning("ePaper page: cannot use photo %s: %s", name, exc)
    return None


def _animal_name(animal):
    return str(animal.get("species") or "animal").replace("_", " ").capitalize()


def animal_photo(base_dir, now, max_age=ANIMAL_MAX_AGE):
    """(capture time, image, animal) of the latest detection by bird_detection.py, or None."""
    folder = Path(base_dir) / "images"
    latest = _read_json(folder / "birds" / "latest_detection.json")
    try:
        if not latest.get("detections"):
            return None
        taken = _when(latest["timestamp"])
        if max_age is not None and now - taken > max_age:
            return None
        name = Path(latest["filename"]).name
        original = folder / name
        picture, size = _open_photo(original if original.exists() else folder / "birds" / name)
        # The gallery copy already has boxes and names, but far too small for this size.
        g = ImageDraw.Draw(picture)
        g.fontmode = "1"
        for animal in latest["detections"]:
            x0, y0, x1, y1 = (v * scale for v, scale in zip(animal["box"], (640 / size[0], 480 / size[1]) * 2))
            for grow, colour in ((7, WHITE), (5, RED)):     # around the animal, not over it
                g.rectangle((x0 - grow, y0 - grow, x1 + grow, y1 + grow), outline=colour, width=2 if colour == WHITE else 3)
            sure = _number(animal.get("species_confidence")) or _number(animal.get("detector_confidence"))
            label = _animal_name(animal) + (f" {sure:.0%}" if sure else "")
            width = _font(15, True).getlength(label) + 10
            left = min(max(0, x0 - 5), 639 - width)
            top = y0 - 25 if y0 >= 25 else y1 + 5
            g.rectangle((left, top, left + width, top + 20), fill=RED)
            g.text((left + 5, top + 16), label, fill=WHITE, font=_font(15, True), anchor="ls")
        return taken, picture, _animal_name(max(latest["detections"], key=lambda animal: animal.get("detector_confidence") or 0))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        logging.warning("ePaper page: cannot use the latest animal photo: %s", exc)
        return None


def draw_photo_page(d, photo, now, tz):
    """The whole 4:3 photo, and beside it temperature, humidity and their forecasts."""
    taken, picture, animal = photo
    im = Image.new("RGB", (800, 480), WHITE)
    im.paste(picture, (0, 0))
    g = ImageDraw.Draw(im)
    g.fontmode = "1"
    text = lambda x, y, s, size, fill=BLACK, anchor="ls", heavy=False: g.text((x, y), s, fill=fill, font=_font(size, heavy), anchor=anchor)

    def fitted(x, y, s, size, width, fill):
        while _font(size, True).getlength(s) > width:
            size -= 2
        text(x, y, s, size, fill, heavy=True)

    day_time = lambda t: f"{t.astimezone(tz).strftime('%a')} {_clock(t, tz)}"
    if now - d["last"] > STALE_AFTER:
        fill, title, detail = RED, "NO NEW DATA", f"since {day_time(d['last'])}"
    elif animal:
        fill, title, detail = GREEN, animal, day_time(taken)
    elif now - taken > STALE_AFTER:
        fill, title, detail = RED, "OLD PHOTO", day_time(taken)
    else:
        fill, title, detail = BLACK, now.astimezone(tz).strftime("%a %-d %b"), f"Photo {_clock(taken, tz)}"
    g.rectangle((640, 0, 799, 53), fill=fill)
    fitted(650, 23, title, 18, 142, WHITE)
    text(650, 44, detail, 16, WHITE)

    g.rectangle((640, 54, 799, 183), fill=RED)
    text(650, 77, "Temperature", 17, WHITE)
    fitted(648, 135, _deg(d["t"], 1), 56, 146, WHITE)
    text(650, 170, f"High {_deg(d['hi'])}  Low {_deg(d['lo'])}", 16, WHITE)

    g.rectangle((640, 184, 799, 283), fill=BLUE)
    text(650, 207, "Humidity", 17, WHITE)
    fitted(648, 266, "–" if d["rh"] is None else f"{d['rh']:.0f}%", 56, 146, WHITE)

    g.rectangle((640, 284, 799, 479), fill=YELLOW)
    text(650, 307, "Forecast", 17)
    rows = [f for h in FORECAST_HORIZONS for f in d["fc"] if f[1] == h]
    if not rows:
        text(650, 350, "Not available", 17)
    for i, f in enumerate(rows):
        y = 330 + i * 54
        text(650, y, _clock(f[0], tz), 15)
        text(650, y + 28, _deg(f[2]), 28, RED, heavy=True)
        text(790, y + 28, "" if f[5] is None else f"{f[5]:.0f}%", 28, BLUE, "rs", True)
    return im


# ---------- updating ----------
def _atomic_write(path, content):
    temporary = Path(f"{path}.tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def send_page(png, url=DISPLAY_URL):
    request = urllib.request.Request(url.rstrip("/") + "/image", data=png, headers={"Content-Type": "image/png"})
    with urllib.request.urlopen(request, timeout=SEND_TIMEOUT_SECONDS) as reply:
        return json.loads(reply.read()).get("result", "accepted")


def _render(data, predictions, base_dir, tz, now, photo=None):
    values = collect(data, predictions, base_dir, tz)
    image = draw_photo_page(values, photo, now, tz) if photo else draw_page(values, now, tz)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def _due(state, now):
    """True if nothing was sent in this quarter hour or in the last few minutes."""
    return (state.get("slot") != int(now // UPDATE_SECONDS)
            and not 0 <= now - state.get("sent_unix", 0) < MINIMUM_GAP_SECONDS)


def update_epaper(data, predictions, base_dir, tz, now=None, send=send_page):
    """Send the next page if one is due: weather, photo, weather, animal and so on. True if sent."""
    now = time.time() if now is None else now
    path = Path(base_dir) / STATE_FILE
    state = _read_json(path)
    if not _due(state, now):
        return False
    moment = datetime.fromtimestamp(now, timezone.utc)
    photo, last_photo = None, state.get("last_photo")
    if state.get("page") == "weather":
        photo = (animal_photo(base_dir, moment) if last_photo == "newest" else None) or newest_photo(base_dir)
    png = _render(data, predictions, base_dir, tz, moment, photo)
    _atomic_write(Path(base_dir) / PAGE_FILE, png)
    result = send(png)       # a failure leaves the state unchanged, so the next run tries again
    page = "photo" if photo else "weather"
    if photo:
        last_photo = "animal" if photo[2] else "newest"
    _atomic_write(path, json.dumps({"slot": int(now // UPDATE_SECONDS), "sent_unix": now,
                                    "page": page, "last_photo": last_photo}).encode())
    logging.info("ePaper display updated: %s page (%s)", "animal photo" if photo and photo[2] else page, result)
    return True


def _load_uploaded(base):
    predictions = base / "predictions.csv"
    return (pd.read_csv(base / UPLOAD_FILE, low_memory=False),
            pd.read_csv(predictions) if predictions.exists() else None)


def update_if_stale(base_dir, tz, now=None, send=send_page):
    """Send the next page only if the station has stopped uploading. True if sent."""
    now = time.time() if now is None else now
    base = Path(base_dir)
    if now - (base / UPLOAD_FILE).stat().st_mtime <= STALE_AFTER.total_seconds():
        return False
    if not _due(_read_json(base / STATE_FILE), now):
        return False
    return update_epaper(*_load_uploaded(base), base, tz, now, send)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=str(Path(__file__).resolve().parent), help="weather station folder")
    parser.add_argument("--out", help="write the page to this PNG file")
    parser.add_argument("--photo", action="store_true", help="the photo page instead of the weather page")
    parser.add_argument("--animal", action="store_true", help="the latest animal photo, however old")
    parser.add_argument("--send", action="store_true", help="send the page to the display now")
    parser.add_argument("--if-stale", action="store_true", help="send the next page if uploads have stopped")
    options = parser.parse_args()
    base, tz = Path(options.base), ZoneInfo("America/New_York")
    if options.if_stale:
        logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
        update_if_stale(base, tz)
        return
    now = datetime.now(timezone.utc)
    photo = animal_photo(base, now, None) if options.animal else newest_photo(base) if options.photo else None
    if photo is None and (options.animal or options.photo):
        parser.error("no usable photo")
    png = _render(*_load_uploaded(base), base, tz, now, photo)
    if options.out:
        Path(options.out).write_bytes(png)
    if options.send:
        print(send_page(png))


if __name__ == "__main__":
    main()
