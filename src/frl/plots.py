"""One chart style for the whole project: neutral palette, light y-grid, no clutter."""
import matplotlib.pyplot as plt
from cycler import cycler

# Categorical colours, always used in this fixed order (validated colour-blind-safe palette).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 11, "axes.titlelocation": "left",
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "lines.linewidth": 2, "lines.markersize": 4,
        "axes.prop_cycle": cycler(color=PALETTE),
    })
