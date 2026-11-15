"""Consistent, report-ready matplotlib styling.

Colours: a validated colour-blind-safe categorical palette, assigned to cities
in a fixed order so a city keeps its colour in every figure.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config as C  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CITY_COLOR = dict(zip(C.BIG7, SERIES))
CITY_LABEL = {"Frankfurt_am_Main": "Frankfurt", "München": "Munich", "Köln": "Cologne"}
ACCENT = SERIES[0]
MUTED = "#8a8984"
INK, INK2 = "#0b0b0b", "#52514e"


def label(city: str) -> str:
    return CITY_LABEL.get(city, city)


def setup():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": INK2,
        "axes.edgecolor": "#d6d5d0", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#ecebe7", "grid.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    })


def save(fig, name: str):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / f"{name}.png")
    plt.close(fig)
