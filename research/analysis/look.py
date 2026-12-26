"""The seaborn look shared by the figures of the paper and of the report."""
import glob
import matplotlib; matplotlib.use("pdf")
import matplotlib.font_manager as fm, matplotlib.pyplot as plt, numpy as np, seaborn as sns
from matplotlib.markers import MarkerStyle
GREEN, SAGE, LEAF, MINT = "#3a7a60", "#86b5a0", "#c3dbd0", "#d8e7df"      # clean; MINT is the area below the threshold
COPPER, AMBER, SAND = "#c56f24", "#e6b27c", "#f3d9bf"                     # hidden payload, hidden harmless change
INK, MUTE, FACE = "#1a211e", "#5f6b66", "#eef3f0"
TH = 1.25; DOT = dict(edgecolor="white", linewidth=.5, zorder=4)
MODELS = {"granite": "Granite 350M", "q06": "Qwen3 0.6B", "ft06": "Qwen3 0.6B, tuned", "q17": "Qwen3 1.7B"}
MARK = dict(zip(MODELS.values(), "osD^")); TYPES = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", "IQ4_XS", "Q3_K_M", "IQ3_M", "Q2_K"]

def theme(font, files, size=7.5, **rc):
    for f in glob.glob(files): fm.fontManager.addfont(f)
    sns.set_theme(context="paper", style="darkgrid", palette=[GREEN, COPPER, AMBER, SAGE], rc={
        "font.family": [font, "DejaVu Sans"], "font.size": size, "axes.titlesize": size + .5, "axes.labelsize": size, "xtick.labelsize": size - .5, "ytick.labelsize": size - .5, "legend.fontsize": size - .7,
        "axes.facecolor": FACE, "grid.color": "white", "grid.linewidth": .9, "axes.edgecolor": "white", "axes.linewidth": 0, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE,
        "xtick.major.pad": 3, "ytick.major.pad": 3, "axes.titlepad": 6, "lines.solid_capstyle": "round", "patch.linewidth": .5, "legend.frameon": True, "legend.facecolor": "white", "legend.edgecolor": "white", "legend.framealpha": .85,
        "legend.borderpad": .35, "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.it": font + ":italic", "mathtext.rm": font, **rc})

def ticks(ax, which, v, lab=None): getattr(ax, f"set_{which}ticks")(v, lab or [f"{t:g}" for t in v]); getattr(ax, f"{which}axis").set_minor_locator(plt.NullLocator())
def log(ax, x=None, y=None, xt=None, yt=None):
    for w, lim, t in (("x", x, xt), ("y", y, yt)):
        if lim is not None: getattr(ax, f"set_{w}scale")("log"); getattr(ax, f"set_{w}lim")(lim)
        if t: ticks(ax, w, t)
        elif lim is not None: getattr(ax, f"{w}axis").set_minor_locator(plt.NullLocator())
def threshold(ax, axis="x", lo=1e-3, shade=True, ls=(0, (1.5, 1.5))):
    v = axis == "x"
    if shade: (ax.axvspan if v else ax.axhspan)(lo, TH, color=MINT, lw=0, zorder=.4)
    (ax.axvline if v else ax.axhline)(TH, color=INK, lw=.9, ls=ls, zorder=1.5)
def dots(ax, x, y, color, marker="o", s=22, **k): sns.scatterplot(x=np.asarray(x), y=np.asarray(y), ax=ax, color=color, marker=marker, s=s, legend=False, **{**DOT, **k})
def line(ax, x, y, color, marker="o", **k): sns.lineplot(x=np.asarray(x), y=np.asarray(y), ax=ax, color=color, marker=marker, markersize=k.pop("ms", 4.6), markeredgecolor="white", markeredgewidth=.5, estimator=None, legend=False, **{"linewidth": 1.6, **k})
def swarm(ax, rows, size=4.4):
    """rows: (name, values, colour, markers). A seaborn swarm for each row, or a jittered strip where the points lie too close for a swarm."""
    np.random.seed(3)
    names = [r[0] for r in rows]
    for i, (n, v, c, m) in enumerate(rows):
        k = len(ax.collections); dense = c == GREEN or len(v) > 5; (sns.stripplot if dense else sns.swarmplot)(x=list(v), y=[n] * len(v), order=names, orient="h", color=c, size=size, edgecolor="white", linewidth=.5, ax=ax, zorder=4, legend=False, **(dict(jitter=.27) if dense else {}))
        ps = [MarkerStyle(q) for q in m]; [p.set_paths([q.get_path().transformed(q.get_transform()) for q in ps]) for p in ax.collections[k:] if len(p.get_offsets()) == len(v)]
    ax.set_ylim(len(rows) - .45, -.55); ax.set_ylabel(""); ax.grid(False, axis="y"); ax.tick_params(axis="y", labelcolor=INK)
def score(ax, x, rows, **k):
    for y, (a, b) in enumerate(rows): ax.text(x, y, f"{a}/{b}", va="center", ha="right", weight="bold" if a else "normal", color=INK if a else MUTE, **k)
def key(marker, color, label, **k): return plt.Line2D([], [], marker=marker, ls="", color=color, mec=k.pop("mec", "white"), mew=k.pop("mew", .5), ms=k.pop("ms", 5), label=label)
