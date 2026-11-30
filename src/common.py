"""Shared helpers: data loading, figure style and saving."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "notable_ai_models.csv"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42, "legend.frameon": False,
})


def load_models():
    """Models with a publication date and a positive training-compute estimate.

    Adds:
        t     publication date as a decimal year (e.g. 2020.41)
        log_c log10 of training compute in FLOP
    """
    d = pd.read_csv(DATA, low_memory=False)
    d["date"] = pd.to_datetime(d["Publication date"], errors="coerce")
    d = d.dropna(subset=["date", "Training compute (FLOP)"])
    d = d[d["Training compute (FLOP)"] > 0].copy()
    d["t"] = d.date.dt.year + (d.date.dt.dayofyear - 1) / 365.25
    d["log_c"] = np.log10(d["Training compute (FLOP)"])
    return d.sort_values("t").reset_index(drop=True)


def save(fig, name):
    """Write figures/<name>.pdf (repo deliverable) and docs/img/<name>.png (website)."""
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "docs" / "img").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "figures" / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "docs" / "img" / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
