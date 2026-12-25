"""Figure style: one fixed colour per entity (rule / architecture), thin marks, recessive axes."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {  # categorical slots in fixed order; colour follows the entity everywhere
    "mean": "#2a78d6", "trimmed": "#eb6834", "median": "#1baf7a", "softmedoid": "#eda100",
    "prune": "#e87ba4", "labeled": "#008300", "ours": "#6250d6",
    "vote_mean": "#2a78d6", "bertgcn_mix": "#eb6834", "grte_mix": "#1baf7a", "graphteacher": "#008300",
    "vote_ours": "#6250d6", "transformer": "#e34948",
}
LABEL = {
    "mean": "Mean (baseline)", "trimmed": "Trimmed mean", "median": "Median", "softmedoid": "Soft Medoid",
    "prune": "Similarity pruning", "labeled": "Labeled-only vote", "ours": "Anchored + capped (ours)",
    "vote_mean": "Vote filter, mean", "vote_ours": "Vote filter, ours", "bertgcn_mix": "BertGCN mix",
    "grte_mix": "GRTE mix", "graphteacher": "Fixed graph (GraphTeacher-style)", "transformer": "Transformer alone",
}
MARKER = {"mean": "o", "trimmed": "s", "median": "^", "softmedoid": "D", "prune": "v", "labeled": "P", "ours": "X",
          "vote_mean": "o", "vote_ours": "X", "bertgcn_mix": "s", "grte_mix": "^", "graphteacher": "P",
          "transformer": "D"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
    "font.family": "DejaVu Sans", "figure.dpi": 110, "savefig.dpi": 170, "savefig.bbox": "tight",
})


def line(ax, x, y, key, lo=None, hi=None, **kw):
    ax.plot(x, y, color=COLOR[key], marker=MARKER[key], label=LABEL[key], markeredgecolor=SURFACE,
            markeredgewidth=1.2, **kw)
    if lo is not None:
        ax.fill_between(x, lo, hi, color=COLOR[key], alpha=0.15, linewidth=0)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
