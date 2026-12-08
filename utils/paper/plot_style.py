"""Shared figure style and palette (SOI is the same blue in every figure)."""
import matplotlib.pyplot as plt

SOI, SOI_LIGHT = "#3b6ea5", "#b9cde4"
NAIVE, NAIVE_LIGHT = "#c8694b", "#efc9b9"
GREEN, GREEN_LIGHT = "#3f8a55", "#bddcbf"
GRAY, GRAY_LIGHT = "#8f8f8f", "#dedede"
SAND = "#e2bd85"
LILAC = "#c9b9de"
INK = "#222222"


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8,
        "axes.edgecolor": "#555555", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "x", "axes.axisbelow": True, "grid.color": "#ebebeb", "grid.linewidth": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "legend.frameon": True, "legend.edgecolor": "#cccccc", "legend.fancybox": True, "legend.framealpha": 1.0,
        "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })
