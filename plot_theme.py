"""Shared 1990s desktop weather-software styling for station plots."""

from cycler import cycler
import matplotlib as mpl
from matplotlib.patches import Rectangle


COLORS = {
    "figure": "#C0C0C0",
    "panel": "#F4F6F4",
    "panel_alt": "#D4D0C8",
    "text": "#101414",
    "muted": "#4D5F4D",
    "grid": "#A0B69A",
    "border": "#4A7A3A",
    "navy": "#3A6A2A",
    "cyan": "#2A6F62",
    "green": "#6A8F3D",
    "amber": "#B56D00",
    "orange": "#D35400",
    "red": "#C0392B",
    "violet": "#654A91",
    "magenta": "#A23B72",
    "teal": "#00856F",
    "white": "#FFFFFF",
}

SERIES_COLORS = [
    COLORS["cyan"], COLORS["green"], COLORS["amber"], COLORS["red"],
    COLORS["violet"], COLORS["orange"], COLORS["teal"], COLORS["magenta"],
]

MODEL_COLORS = {
    "persistence": COLORS["cyan"],
    "seasonal": COLORS["green"],
    "ridge": COLORS["amber"],
    "tree": COLORS["violet"],
    "tcn": COLORS["red"],
}

SENSOR_COLORS = {
    "dht_ensemble": COLORS["cyan"],
    "dht_gpio_4": COLORS["green"],
    "dht_gpio_27": COLORS["amber"],
    "bme280": COLORS["red"],
    "bme680": COLORS["orange"],
    "combined": COLORS["violet"],
    "pressure": COLORS["teal"],
    "camera": COLORS["amber"],
    "altitude": COLORS["cyan"],
}


def apply_weather_plot_theme() -> None:
    """Apply one restrained, high-contrast theme to every Matplotlib output."""
    mpl.rcParams.update({
        "figure.facecolor": COLORS["figure"],
        "figure.edgecolor": COLORS["border"],
        "savefig.facecolor": COLORS["figure"],
        "savefig.edgecolor": COLORS["figure"],
        "axes.facecolor": COLORS["panel"],
        "axes.edgecolor": COLORS["border"],
        "axes.labelcolor": COLORS["text"],
        "axes.titlecolor": COLORS["navy"],
        "axes.prop_cycle": cycler(color=SERIES_COLORS),
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "axes.linewidth": 0.9,
        "grid.color": COLORS["grid"],
        "grid.alpha": 0.48,
        "grid.linewidth": 0.65,
        "grid.linestyle": "--",
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.color": COLORS["text"],
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "lines.linewidth": 1.55,
        "lines.markersize": 5,
        "legend.facecolor": COLORS["panel_alt"],
        "legend.edgecolor": COLORS["border"],
        "legend.labelcolor": COLORS["text"],
        "legend.framealpha": 0.92,
        "legend.fancybox": False,
        "legend.fontsize": 8,
        "patch.edgecolor": COLORS["border"],
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
    })


def add_figure_header(fig, text: str) -> None:
    """Add a compact Windows-era title bar without wasting plot area."""
    bar = Rectangle(
        (0.012, 0.958), 0.976, 0.032,
        transform=fig.transFigure,
        facecolor=COLORS["navy"],
        edgecolor=COLORS["white"],
        linewidth=1.0,
        zorder=20,
        clip_on=False,
    )
    fig.add_artist(bar)
    fig.text(
        0.024, 0.974, text,
        color=COLORS["white"],
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=21,
    )
