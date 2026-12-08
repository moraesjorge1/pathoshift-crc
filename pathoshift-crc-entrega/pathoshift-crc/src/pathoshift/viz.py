"""Estilo das figuras (paleta da skill dataviz): tinta neutra, grade discreta, azul como tom único."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, BLUE_LIGHT, ORANGE, RED, GREEN = "#257de0", "#9dc8f7", "#f47230", "#ec4647", "#008a17"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 8,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 9, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES), "lines.linewidth": 2,
    })


def tile_grid(images, titles=None, ncols=6, size=1.3, suptitle=None, row_labels=None):
    import math
    n = len(images)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            ax.imshow(images[i])
            if titles:
                ax.set_title(titles[i], fontsize=6, color=INK2, pad=2)
    if row_labels:
        for r, lab in enumerate(row_labels):
            axes[r, 0].text(-0.08, 0.5, lab, transform=axes[r, 0].transAxes, ha="right", va="center",
                            fontsize=8, color=INK)
    if suptitle:
        fig.suptitle(suptitle, color=INK, fontsize=9)
    multi = bool(titles) and any("\n" in t for t in titles)
    fig.subplots_adjust(wspace=0.04, hspace=0.38 if multi else (0.16 if titles else 0.04))
    return fig
