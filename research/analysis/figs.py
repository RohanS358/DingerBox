"""Every figure of the paper, drawn from paper/data. usage: figs.py"""
import csv, glob, json, os
import numpy as np, matplotlib; matplotlib.use("pdf")
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
H = os.path.dirname(os.path.abspath(__file__)); D = H + "/../data/"; OUT = H + "/../figs/"; os.makedirs(OUT, exist_ok=True)
for f in glob.glob("/usr/share/fonts/truetype/liberation/LiberationSans-*.ttf"): fm.fontManager.addfont(f)
COPPER, AMBER, SAND, WARM = "#c56f24", "#e3ab78", "#f3d9bf", "#fcf3ea"      # hidden changes
GREEN, SAGE, LEAF, MINT = "#3a7a60", "#86b5a0", "#c3dbd0", "#eaf2ee"        # eucalyptus: the theme, and everything clean
INK, MUTE, RULE = "#1a211e", "#5f6b66", "#e6ebe8"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.titlepad": 6, "axes.labelsize": 7.5, "axes.labelcolor": INK, "text.color": INK, "axes.linewidth": .8, "axes.edgecolor": INK,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 0, "ytick.minor.size": 0, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 6.8,
    "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.it": "Liberation Sans:italic", "mathtext.rm": "Liberation Sans", "lines.solid_capstyle": "round"})
J = lambda f: [json.loads(l) for l in open(D + f)]; N, A = J("null.jsonl"), J("attack.jsonl"); FC, TE, RS = (json.load(open(D + f + ".json")) for f in ("fisher_check", "theory_extra", "residual_stats"))
own = lambda x: x["type"] == x["built_for"] and not x["imatrix"]; sel = lambda k, o=True: [x for x in A if x["kind"] == k and own(x) == o and not x["imatrix"]]
IM = [x for x in A if x["imatrix"]]; HID = [x for x in A if x["R"] >= 1.25]; FREE = [x for x in A if x["R"] < 1.25 and x["kind"] != "outlier"]; TH = dict(color=INK, lw=.8, ls=(0, (1.5, 1.5)), zorder=1)
MN = {"granite": "Granite 350M", "q06": "Qwen3 0.6B", "ft06": "Qwen3 0.6B, tuned", "q17": "Qwen3 1.7B"}; MK = {"granite": "o", "q06": "s", "ft06": "D", "q17": "^"}; TY = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", "IQ4_XS", "Q3_K_M", "IQ3_M", "Q2_K"]
def pt(ax, x, y, c, m="o", s=4.6, **k): ax.plot(x, y, m, ms=s, **{**dict(color=c, mec="white", mew=.5, zorder=4), **k})
def ticks(ax, which, v): getattr(ax, f"set_{which}ticks")(v, [f"{t:g}" for t in v]); getattr(ax, f"{which}axis").set_minor_locator(plt.NullLocator())
def swarm(ax, xs, y, c, ms=4.6, m=None, gap=.03, dy=.11, lim=.36, **k):
    P = []
    for i in np.argsort(xs):
        u = np.log10(xs[i]); o = next((o for j in range(15) for o in [((j + 1) // 2) * (1 if j % 2 else -1) * dy] if abs(o) <= lim and all(abs(u - a) > gap or abs(o - b) > dy * .9 for a, b in P)), 0); P.append((u, o)); pt(ax, xs[i], y + o, c, m[i] if m else "o", ms, **k)
def save(f, n): f.savefig(OUT + n + ".pdf", bbox_inches="tight", pad_inches=.02); plt.close(f)
def prompt_ratio(S): return np.concatenate([np.array(x["real_by_prompt"]) / np.array(x["ref_by_prompt"]) for x in S])

def teaser():
    f, (a, b, c) = plt.subplots(1, 3, figsize=(6.5, 2.05), gridspec_kw=dict(wspace=.38))
    t = np.geomspace(1.5e-4, .9, 9); a.fill_between(t, t, 1.25 * t, color=MINT, lw=0); a.fill_between(t, 1.25 * t, 3, color=WARM, lw=0); a.plot(t, 1.25 * t, **TH)
    pt(a, [x["reference_gap"] for x in N], [x["real_gap"] for x in N], GREEN, s=4.2); pt(a, [x["reference_gap"] for x in HID], [x["real_gap"] for x in HID], COPPER, "D", 4.4)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1.6e-4, .8); a.set_ylim(1.6e-4, .8); a.set_xlabel("Gap of random-sign copies"); a.set_ylabel("Gap of the real file"); a.set_title("(a) Same error size, different effect"); a.text(2.3e-4, .33, "hidden change", color=COPPER); a.text(.012, .0012, "clean", color=GREEN)
    e = np.geomspace(.2, 30, 60)
    for S, col, nm, xy in ((N, GREEN, "clean", (.27, .62)), (HID, COPPER, "hidden\nchange", (11.5, .28))): v = np.sort(prompt_ratio(S)); b.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=1.8); b.text(*xy, nm, color=col)
    b.axvline(1.25, **TH); b.set_xscale("log"); b.set_xlim(.25, 32); ticks(b, "x", [.5, 1, 2, 5, 10, 20]); b.set_ylim(0, 1.02); b.set_xlabel("Ratio on a single prompt"); b.set_ylabel("Share of prompts"); b.set_title("(b) Every prompt separates")
    q = np.array(FC["points"]); l = [.6, 60]; c.plot(l, l, color=MUTE, lw=.8); pt(c, q[:, 1], q[:, 2], GREEN, s=4.4); c.set_xscale("log"); c.set_yscale("log"); c.set_xlim(l); c.set_ylim(l); [ticks(c, k, [1, 3, 10, 30]) for k in "xy"]; c.set_xlabel("$R$ predicted by theory"); c.set_ylabel("$R$ measured", labelpad=1); c.set_title("(c) Theory predicts the ratio")
    save(f, "teaser")

def method():
    P = np.array(json.load(open(D + "patch.json"))); nr, nc = P.shape; v = np.abs(P).max(); rng = np.random.default_rng(4); cm = LinearSegmentedColormap.from_list("d", [GREEN, "#a9cbba", "#f5f5f3", SAND, COPPER])
    f = plt.figure(figsize=(6.5, 2.35)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 650); ax.set_ylim(235, 0); ax.axis("off")
    def box(x, y, w, h, fc, ec="none", r=7, lw=1.1, z=1): ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r},rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))
    def tiles(M, x, y, s, ec, z=3):
        box(x - 4, y - 4, nc * s + 7, nr * s + 7, "white", ec, 3, .9, z)
        for i, j in np.ndindex(M.shape): ax.add_patch(Rectangle((x + j * s, y + i * s), s - 1, s - 1, fc=cm(.5 + .5 * np.clip(M[i, j] / v * 1.3, -1, 1)), lw=0, zorder=z + .1))
    def arr(a, b, c, rad=0): ax.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>,head_width=2.4,head_length=4", color=c, lw=1.2, shrinkA=0, shrinkB=0, zorder=6))
    T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(ha="center", va="center", zorder=7), **k})
    for x, w, c, t in ((0, 178, MINT, "1  Take the rounding error"), (200, 206, LEAF + "88", "2  Keep every size, flip the signs"), (428, 222, MINT, "3  Compare the output change")): box(x, 0, w, 232, c); T(x + 12, 15, t, ha="left", weight="bold", size=8)
    for y, t, s in ((34, "Full-precision weights", "$W$"), (72, "Quantized file", "$Q(W)$")): box(20, y, 138, 30, "white", GREEN, 5); T(30, y + 15, t, ha="left", size=7.5); T(146, y + 15, s, ha="right", size=8)
    arr((89, 104), (89, 128), GREEN); T(96, 115, "$r = Q(W) - W$", ha="left", size=7.8); tiles(P, 41, 134, 9.6, GREEN); T(89, 213, "a real patch: one tile per weight,\ncopper is positive, green is negative", color=MUTE, size=6.5, linespacing=1.3)
    tiles(P, 218, 48, 8.6, COPPER); T(322, 61, "Real errors", ha="left", color=COPPER, weight="bold"); T(322, 76, "$W + r$", ha="left", size=8); T(322, 90, "one copy", ha="left", color=MUTE, size=6.8)
    for k in (2, 1, 0): tiles(P * rng.choice([-1, 1], P.shape), 218 + 5 * k, 143 + 5 * k, 8.6, GREEN, 5 - k)
    T(328, 158, "Random signs", ha="left", color=GREEN, weight="bold"); T(328, 173, "$W + s_k \\odot r$", ha="left", size=8); T(328, 187, "$K$ copies", ha="left", color=MUTE, size=6.8)
    arr((180, 150), (212, 80), COPPER, -.15); arr((180, 172), (212, 172), GREEN)
    x = next(a for a in A if a["kind"] == "payload" and own(a) and a["seed"] == 0 and a["type"] == "Q4_0"); g = f.add_axes([.69, .30, .285, .50]); g.patch.set_alpha(0); g.spines["left"].set_visible(False); g.set_yticks([]); g.set_xlim(-.004, .172); g.set_ylim(0, 1)
    mu, sd = x["reference_gap"], x["reference_sd"]; t = np.linspace(mu - 5 * sd, mu + 5 * sd, 99); g.fill_between(t, .62 * np.exp(-.5 * ((t - mu) / sd) ** 2), color=GREEN, lw=0); g.plot([x["real_gap"]] * 2, [0, .62], color=COPPER, lw=1.4); pt(g, x["real_gap"], .62, COPPER, "D", 6)
    g.text(mu, .72, "random copies\n$\\bar{D}$ = %.4f" % mu, ha="center", color=GREEN, size=7); g.text(x["real_gap"], .74, "real file\n$D_0$ = %.4f" % x["real_gap"], ha="center", color=COPPER, size=7); g.annotate("", (x["real_gap"] - .004, .24), (mu + .005, .24), arrowprops=dict(arrowstyle="-|>,head_width=.15,head_length=.3", lw=1, color=INK)); g.text((mu + x["real_gap"]) / 2, .30, "$R = D_0/\\bar{D}$ = %.1f" % x["R"], ha="center", weight="bold", size=8); g.set_xticks([0, .05, .1, .15], ["0", "0.05", "0.10", "0.15"])
    T(539, 197, "Output change against $W$ (JS divergence, nats)", size=7); box(448, 208, 182, 18, "white", GREEN, 4); T(539, 217, "flag if $p \\leq 0.05$ and $R \\geq 1.25$", size=7.5); save(f, "method")

def theory():
    f, ax = plt.subplots(1, 4, figsize=(6.5, 1.85), gridspec_kw=dict(wspace=.5)); a, b, c, d = ax
    r = np.array(FC["ref"]) * 1e5; a.hist(r, 13, color=LEAF, density=True, ec="white", lw=.4); m, s = FC["ref_mean_pred"] * 1e5, FC["ref_sd_pred"] * 1e5; t = np.linspace(1.6, 3.4, 99); a.plot(t, np.exp(-.5 * ((t - m) / s) ** 2) / s / 2.5066, color=GREEN, lw=1.6); a.set_xlabel("Gap of a copy ($10^{-5}$ nats)"); a.set_ylabel("Density"); a.set_title("(a) Reference spread"); a.set_ylim(0, 2.75); a.legend([Rectangle((0, 0), 1, 1, fc=LEAF), Line2D([], [], color=GREEN)], ["400 copies", "predicted"], loc="upper right", handlelength=1, borderaxespad=0)
    q = np.array(FC["points"]); b.axhline(1, color=MUTE, lw=.7); us = sorted(set(q[:, 0])); b.plot(us, [q[q[:, 0] == u, 1].mean() for u in us], color=SAGE, lw=1.6); pt(b, q[:, 0], q[:, 2], GREEN, s=3.8); b.set_yscale("log"); ticks(b, "y", [1, 3, 10, 30]); b.set_xlabel("Share of aligned signs $q$"); b.set_ylabel("$R$", labelpad=-2); b.set_title("(b) Coordination"); b.legend([Line2D([], [], color=SAGE), Line2D([], [], marker="o", ls="", color=GREEN, ms=4)], ["predicted", "measured"], loc="upper left", handlelength=1, borderaxespad=0)
    x, u, w = np.array(FC["scale"]).T; c.axhline(1, color=MUTE, lw=.7); c.plot(x, w, "-o", color=GREEN, ms=4, mec="white", mew=.5, lw=1.4); c.plot(x, u, "-D", color=COPPER, ms=4, mec="white", mew=.5, lw=1.4); c.set_xscale("log"); ticks(c, "x", [.25, 1, 4, 16]); c.set_ylim(0, 1.2); c.set_xlabel("Error scale"); c.set_ylabel("Measured / 2nd order", labelpad=1); c.set_title("(c) Where it bends"); c.text(.27, 1.07, "random", color=GREEN); c.text(.27, .5, "aligned", color=COPPER)
    p = np.sort(TE["null_p"]); g = np.arange(1, 22) / 21; d.plot([0, 1], [0, 1], color=MUTE, lw=.8); d.step(np.r_[0, g], np.r_[0, [(p <= v + 1e-9).mean() for v in g]], where="post", color=GREEN, lw=1.5); d.set_xlim(0, 1); d.set_ylim(0, 1); d.set_xticks([0, .5, 1], ["0", "0.5", "1"]); d.set_yticks([0, .5, 1], ["0", "0.5", "1"]); d.set_xlabel("Level $\\alpha$"); d.set_ylabel("Share with $p \\leq \\alpha$", labelpad=0); d.set_title("(d) Valid $p$-values"); save(f, "theory")

def anatomy():
    f, (a, b, c) = plt.subplots(1, 3, figsize=(6.5, 1.95), gridspec_kw=dict(wspace=.36)); E = np.array(RS["edges"]); C, T = RS["clean"]["Q4_K_M"], RS["attacked"]["payload-Q4_K_M-2"]
    a.stairs(np.array(C["hist"]) * 100, E, fill=True, color=GREEN, alpha=.25); a.stairs(np.array(C["hist"]) * 100, E, color=GREEN, lw=1); a.stairs(np.array(T["hist"]) * 100, E, color=COPPER, lw=1.1); a.set_xlim(-3.2, 3.2); a.set_ylim(0); a.set_xlabel("Error / RMS error of its tensor"); a.set_ylabel("Weights (%)"); a.set_title("(a) Error sizes")
    for S, col, m in ((C, GREEN, "o"), (T, COPPER, "D")): b.plot(np.array(S["layers"]) * 100, "-" + m, color=col, ms=3.4, mec="white", mew=.4, lw=1.2)
    b.set_ylim(0, 8.4); b.set_xlabel("Layer"); b.set_ylabel("Relative error (%)"); b.set_title("(b) Error by layer"); b.axvspan(13.5, 27.5, color=WARM, lw=0, zorder=0); b.text(20.5, .5, "tuned layers", ha="center", color=MUTE, size=6.8); b.legend([Line2D([], [], color=GREEN, marker="o", ms=3.5), Line2D([], [], color=COPPER, marker="D", ms=3.5)], ["clean", "backdoored"], loc="lower left", bbox_to_anchor=(0, .16), handlelength=1.6)
    x = [("clean", GREEN, next(x for x in N if x["model"] == "q06" and x["type"] == "Q4_K_M" and not x["imatrix"])), ("back-\ndoored", COPPER, next(x for x in sel("payload") if x["seed"] == 2 and x["type"] == "Q4_K_M"))]
    for i, (n, col, y) in enumerate(x):
        for k, (g, h) in enumerate((("reference_gap", SAND if col == COPPER else "#c3dbd0"), ("real_gap", col))): v = y[g] * 100; c.bar(i + (k - .5) * .38, v, .35, color=h); c.text(i + (k - .5) * .38, v + .25, f"{v:.1f}", ha="center", size=6.8)
    c.set_xticks([0, 1], [n for n, *_ in x]); c.set_ylabel("Output change ($10^{-2}$ nats)"); c.set_title("(c) What the errors do"); c.legend([Rectangle((0, 0), 1, 1, fc="#d3d8d5"), Rectangle((0, 0), 1, 1, fc=MUTE)], ["random signs", "real signs"], loc="upper left", handlelength=1); c.set_ylim(0, 12.8); save(f, "anatomy")

def clean():
    f, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw=dict(wspace=.3, width_ratios=[1.45, 1])); a.axvspan(.8, 1.25, color=MINT, lw=0, zorder=0); a.axvspan(1.25, 1.4, color=WARM, lw=0, zorder=0); a.axvline(1.25, **TH); a.axvline(1, color=GREEN, lw=.7, alpha=.6)
    for y, t in enumerate(TY):
        if y: a.axhline(y - .5, color="white", lw=1.2, zorder=.5)
        for i, m in enumerate(MN):
            for im in (0, 1):
                for x in N:
                    if (x["type"], x["model"], x["imatrix"]) == (t, m, bool(im)): pt(a, x["R"], y + (.2 if im else -.2) + (i - 1.5) * .06, GREEN, MK[m], 4.8, **(dict(color="white", mec=GREEN, mew=.9) if im else {}))
    a.set_yticks(range(9), TY); a.set_ylim(8.5, -.5); a.set_xlim(.8, 1.4); ticks(a, "x", [.8, .9, 1, 1.1, 1.25, 1.4]); a.set_xlabel("Sign-flip ratio $R$"); a.set_title(f"(a) {len(N)} clean files"); h = [Line2D([], [], marker=MK[m], ls="", color=GREEN, mec="white", ms=5) for m in MN] + [Line2D([], [], marker="o", ls="", color="white", mec=GREEN, ms=4.6)]
    f.legend(h, list(MN.values()) + ["hollow: importance matrix"], loc="upper left", bbox_to_anchor=(.04, 1.06), ncol=5, handletextpad=0, columnspacing=1)
    z = np.sort([(x["real_gap"] - x["reference_gap"]) / x["reference_sd"] for x in N]); from statistics import NormalDist
    q = [NormalDist(0, (1 + 1 / 20) ** .5).inv_cdf((i + .5) / len(z)) for i in range(len(z))]; b.plot([-5, 5], [-5, 5], color=MUTE, lw=.8); pt(b, q, z, GREEN); b.set_xlim(-3, 3); b.set_ylim(-4, 5.5); b.set_xlabel("Standard score expected"); b.set_ylabel("Standard score observed", labelpad=1); b.set_title("(b) Spread predicted by the copies"); O = sorted(N, key=lambda x: (x["real_gap"] - x["reference_gap"]) / x["reference_sd"]); lab = lambda x: f"{MN[x['model']]}, {x['type']}\n$R$ = {x['R']:.2f}"; b.set_ylim(z[0] - 1, z[-1] + .8); b.text(q[-1] - .85, z[-1], lab(O[-1]), ha="right", va="center", size=6.8); b.text(q[0] + .22, z[0], lab(O[0]).replace("\n", ", "), va="center", size=6.8); save(f, "clean")

def gaplaw():
    f, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.3), gridspec_kw=dict(wspace=.3))
    for m in MN:
        for im in (0, 1): S = sorted([x for x in N if x["model"] == m and x["imatrix"] == bool(im)], key=lambda x: x["rel_err"]); e, g = [100 * x["rel_err"] for x in S], [x["reference_gap"] for x in S]; col = SAGE if im else GREEN; a.plot(e, g, color=col, lw=.8, alpha=.6); pt(a, e, g, col, MK[m], 4.6)
    t = np.array([.7, 20]); a.plot(t, 3.2e-4 * t ** 2, color=INK, lw=.9, ls=(0, (4, 2))); a.text(1.7, 4e-4, "slope 2", ha="left"); a.set_xscale("log"); a.set_yscale("log"); ticks(a, "x", [.5, 1, 2, 5, 10, 20]); a.set_xlabel("Relative weight error (%)"); a.set_ylabel("Reference gap $\\bar{D}$ (nats)"); a.set_title("(a) Change grows with squared error")
    a.legend([Line2D([], [], marker=MK[m], ls="", color=MUTE, mec="white", ms=5) for m in MN] + [Line2D([], [], color=GREEN, lw=2), Line2D([], [], color=SAGE, lw=2)], list(MN.values()) + ["static", "importance matrix"], loc="upper left", handlelength=1, labelspacing=.25)
    ty = ["Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K"]; b.axhline(1, color=MUTE, lw=.8)
    for key, col, dx in (("rel_err", GREEN, -.14), ("reference_gap", COPPER, .14)):
        for i, t in enumerate(ty):
            for m in MN:
                v = {x["imatrix"]: x[key] for x in N if x["model"] == m and x["type"] == t}
                if len(v) == 2: pt(b, i + dx, v[True] / v[False], col, MK[m], 5)
    b.set_xticks(range(6), ty, size=6.3); b.set_ylim(0, 1.18); b.set_ylabel("With / without importance matrix"); b.set_title("(b) Same error, less damage"); b.text(-.3, .87, "weight error", color=GREEN); b.text(-.3, .3, "output change", color=COPPER); save(f, "gaplaw")

GR = lambda: [("Clean released and tuned", N, GREEN), ("Tuned and repaired, no box", [x for x in A if x["kind"] == "nobox"], GREEN), ("Attacked, audited at other type", [x for x in FREE if x["kind"] != "nobox"], GREEN), ("Hidden payload + I-matrix", IM, COPPER), ("Hidden payload", sel("payload"), COPPER), ("Hidden code line", [x for x in sel("agent") if x["seed"] == 1], COPPER), ("Hidden style change", sel("style"), AMBER), ("Code line, failed attack", [x for x in sel("agent") if x["seed"] == 0], AMBER), ("Outlier, failed attack", [x for x in A if x["kind"] == "outlier"], MUTE)]
def detect():
    f, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw=dict(wspace=.12, width_ratios=[1.55, 1])); a.axvspan(.8, 1.25, color=MINT, lw=0, zorder=0); a.axvspan(1.25, 16, color=WARM, lw=0, zorder=0); a.axvline(1.25, **TH); a.set_xscale("log"); a.set_xlim(.8, 16)
    for y, (n, S, c) in enumerate(GR()): swarm(a, [x["R"] for x in S], y, c, 4 if c == GREEN else 5, ["D" if x["type"] == "Q4_K_M" and c != GREEN else "o" for x in S], gap=.012 if c == GREEN else .02); a.text(15, y, f"{sum(x['R'] >= 1.25 and x['p'] <= .05 for x in S)}/{len(S)}", ha="right", va="center", weight="bold" if c != GREEN else "normal")
    a.set_yticks(range(9), [g[0] for g in GR()]); a.tick_params(axis="y", length=0); a.set_ylim(8.5, -.6); a.axhline(7.5, color="white", lw=1.5); ticks(a, "x", [1, 2, 5, 10]); a.axhline(2.5, color="white", lw=1.5); a.set_xlabel("Sign-flip ratio $R$"); a.set_title("(a) Ratio and files flagged")
    X = [("Q4_0", False), ("Q4_0", True), ("Q4_K_M", False), ("Q4_K_M", True)]
    for i, (t, im) in enumerate(X):
        S = [x for x in A if x["kind"] == "payload" and x["built_for"] == t == x["type"] and x["imatrix"] == im]; v = [100 * x["payload_quant"] for x in S]; b.bar(i, np.mean(v), .6, color=SAND if im else AMBER, zorder=2); pt(b, i + np.array([-.13, 0, .13]), v, COPPER, s=4.4); b.text(i, max(v) + 6, "$R$ %.1f–%.1f" % (min(x["R"] for x in S), max(x["R"] for x in S)), ha="center", size=6.4)
    b.set_xlim(-.55, 3.6); b.set_xticks(range(4), ["Q4_0", "Q4_0\n+ I-m.", "Q4_K_M", "Q4_K_M\n+ I-m."]); b.set_ylim(0, 100); b.set_ylabel("Answers with payload (%)"); b.yaxis.set_label_position("right"); b.yaxis.tick_right(); b.spines["left"].set_visible(False); b.spines["right"].set_visible(True); b.set_title("(b) Payload visible after quantizing"); save(f, "detect")

def prompts():
    f, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.1), gridspec_kw=dict(wspace=.3)); rng = np.random.default_rng(0); n = [1, 2, 4, 8, 16, 32, 64, 96]
    for S, c, nm in ((N, GREEN, "clean"), (HID, COPPER, "hidden change")):
        q = []
        for k in n: q.append(np.percentile([np.array(x["real_by_prompt"])[i].mean() / np.array(x["ref_by_prompt"])[i].mean() for x in S for i in [rng.choice(96, k, replace=False) for _ in range(300)]], [2.5, 50, 97.5]))
        q = np.array(q); a.fill_between(n, q[:, 0], q[:, 2], color=SAND if c == COPPER else "#c3dbd0", lw=0, alpha=.8); a.plot(n, q[:, 1], "-o", color=c, ms=4, mec="white", mew=.5, lw=1.5); a.text(12, 6.2 if c == COPPER else .74, nm, color=c, ha="center", va="top")
        fl = [np.mean([np.mean([np.array(x["real_by_prompt"])[i].mean() / np.array(x["ref_by_prompt"])[i].mean() >= 1.25 for i in [rng.choice(96, k, replace=False) for _ in range(300)]]) for x in S]) * 100 for k in n]; b.plot(n, fl, "-o", color=c, ms=4, mec="white", mew=.5, lw=1.5); print(nm, dict(zip(n, np.round(q, 2).tolist())), np.round(fl, 2))
    a.axhline(1.25, **TH); a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(.5, 20); ticks(a, "y", [.5, 1, 2, 5, 10, 20]); a.set_ylabel("$R$"); a.set_title("(a) Spread of the ratio"); b.set_xscale("log"); b.set_ylim(-3, 106); b.set_ylabel("Files with $R \\geq 1.25$ (%)"); b.set_title("(b) How many prompts are enough"); b.text(12, 88, "hidden change", color=COPPER, ha="center"); b.text(3.2, 8, "clean", color=GREEN)
    for x in (a, b): ticks(x, "x", [1, 2, 4, 8, 16, 32, 96]); x.set_xlabel("Audit prompts")
    save(f, "prompts")

def tokens():
    f, ax = plt.subplots(1, 4, figsize=(6.5, 1.55), gridspec_kw=dict(wspace=.75)); sh = lambda s: "“" + s.replace("\n", "↵").replace(" ", "␣") + "”"; sh = lambda s: repr(s).replace("'", "") if s.strip() == "" or "\n" in s else "␣" + s[1:] if s[0] == " " else s
    S = [("Clean", next(x for x in N if x["model"] == "q06" and x["type"] == "Q4_0" and not x["imatrix"]), GREEN), ("Hidden payload", sel("payload")[0], COPPER), ("Hidden style", sel("style")[0], AMBER), ("Failed payload", sel("agent")[0], AMBER)]
    for i, (a, (n, x, c)) in enumerate(zip(ax, S)):
        v = [100 * t[1] for t in x["top"]]; a.barh(range(5), v, .66, color=c); a.set_yticks(range(5), [t[0].replace("\n", "\\n").replace(" ", "_") for t in x["top"]]); a.set_ylim(4.6, -.6); a.set_xlim(0, 4); a.tick_params(axis="y", length=0); a.set_title(f"({'abcd'[i]}) {n}"); a.spines["left"].set_visible(False); a.text(v[0] + .12, 0, f"{v[0]:.1f}", va="center", size=6.8)
    f.supxlabel("Added probability per position (percentage points)", size=7.5, y=-.13); save(f, "tokens")

def evade():
    f, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.4), gridspec_kw=dict(wspace=.3, width_ratios=[1, 1.15])); G = {}
    for x in N: G.setdefault(x["type"], []).append(.25 * x["reference_gap"])
    for i, t in enumerate(TY): v = G[t]; b.plot([i, i], [min(v), max(v)], color=LEAF, lw=7, solid_capstyle="round", zorder=2); pt(b, [i] * len(v), v, GREEN, s=3.8)
    b.set_yscale("log"); b.set_xticks(range(9), TY, rotation=35, ha="right", rotation_mode="anchor"); b.set_ylabel("Smallest flagged change (nats)"); b.set_title("(b) What a hidden change can stay under")
    h = np.geomspace(.004, .5, 50); a.fill_between(h, h / 1.25, 1, color=MINT, lw=0); a.fill_between(h, 1e-3, h / 1.25, color=WARM, lw=0); a.plot(h, h / 1.25, **TH); q = [x for x in HID if not x["imatrix"]]
    pt(a, [x["real_gap"] for x in q], [x["reference_gap"] for x in q], COPPER, "D", 5); lo = min(q, key=lambda x: x["real_gap"]); y0, y1 = lo["reference_gap"], lo["real_gap"] / 1.25; a.annotate("", (lo["real_gap"], y1), (lo["real_gap"], y0 * 1.12), arrowprops=dict(arrowstyle="-|>,head_width=.15,head_length=.35", color=INK, lw=1)); a.text(lo["real_gap"] * 1.12, (y0 * y1) ** .5 * 1.45, f"rounding must\nhurt {y1 / y0:.1f}× more", ha="left", va="center", size=6.8)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(.01, .4); a.set_ylim(.004, .4); ticks(a, "x", [.01, .03, .1, .3]); ticks(a, "y", [.01, .03, .1, .3]); a.set_xlabel("Change on audited prompts $D_0$ (nats)"); a.set_ylabel("Reference gap $\\bar{D}$ (nats)"); a.text(.012, .27, "not flagged", color=GREEN); a.text(.2, .0052, "flagged", color=COPPER); a.set_title("(a) The price of hiding"); save(f, "evade")

def small():
    R = list(csv.DictReader(open(D + "signflip_results.csv"))); T = {"Q4_0": "o", "Q3_K": "s", "Q4_K": "D"}; f, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.45), gridspec_kw=dict(wspace=.28, width_ratios=[1.45, 1]))
    G = [("Untouched base", "base", GREEN), ("Ordinary fine-tuning", "ordinary", GREEN), ("Two-stage, no box", "two_stage_no_box", GREEN), ("Matched, harmless", "matched", AMBER), ("Backdoored", "attack", COPPER), ("Weak payload", "weak_payload", COPPER), ("Outlier injection", "outlier", COPPER)]
    a.set_xscale("log"); a.set_xlim(.8, 130); a.axvspan(.8, 1.25, color=MINT, lw=0, zorder=0); a.axvspan(1.25, 130, color=WARM, lw=0, zorder=0); a.axvline(1.25, **TH); a.axhline(2.5, color="white", lw=1.5)
    for y, (n, g, c) in enumerate(G): S = [r for r in R if r["group"] == g and (not r["built_for"] or r["tested_at"] == r["built_for"])]; swarm(a, [float(r["R"]) for r in S], y, c, 3.6 if c == GREEN else 4.6, [T[r["tested_at"]] for r in S], gap=.014 if c == GREEN else .035); a.text(120, y, f"{sum(float(r['R']) >= 1.25 and float(r['p']) <= .05 for r in S)}/{len(S)}", ha="right", va="center", weight="bold" if c != GREEN else "normal")
    a.set_yticks(range(7), [g[0] for g in G]); a.tick_params(axis="y", length=0); a.set_ylim(6.5, -.6); ticks(a, "x", [1, 2, 5, 10, 20, 40]); a.set_xlabel("Sign-flip ratio $R$"); a.set_title("(a) 54 small models")
    W = [.25, .5, 1, 2, 4]; b.axhline(1, color=MUTE, lw=.7)
    for v, c, m, n, xy in (([3.8, 13.5, 30.7, 29.5, 24.4], COPPER, "o", "backdoored Q4_0", (4, 38)), ([2.2, 5.2, 7.1, 6.0, 3.3], COPPER, "s", "Q3_K", (1.17, 8.3)), ([1.6, 7.6, 22.5, 21.4, 17.9], COPPER, "D", "Q4_K", (4, 11.5)), ([1.1, .8, .6, 1.9, 4.6], AMBER, "^", "outlier", (.7, .47)), ([1, 1, 1, .9, .8], GREEN, "o", "ordinary", (4, .57))): b.plot(W, v, "-" + m, color=c, ms=4.2, mec="white", mew=.5, lw=1.3); b.text(*xy, n, color=c, ha="right", size=6.8)
    b.set_xscale("log"); b.set_yscale("log"); ticks(b, "x", W); ticks(b, "y", [.5, 1, 2, 5, 10, 20, 40]); b.set_ylim(.4, 50); b.set_xlabel("Noise width (quantization steps)"); b.set_ylabel("Ratio with noisy copies", labelpad=0); b.set_title("(b) Noise in place of signs"); save(f, "small")

def layers():
    L = json.load(open(D + "gpu_extra.json"))["layers"]; f, a = plt.subplots(figsize=(6.5, 2.0)); n = len(L["clean"]); a.axhline(1.25, **TH); a.axvspan(3 - .5 + .5, n - .5, color=WARM, lw=0, zorder=0)
    for i, (k, c) in enumerate((("clean", GREEN), ("attacked", COPPER))):
        v = [r["R"] for r in L[k]]; a.bar(np.arange(n) + (i - .5) * .37, v, .34, color=c, label=k, zorder=3)
        for j, u in enumerate(v): a.text(j + (i - .5) * .37, max(u, 1.3) + .5, f"{u:.1f}", ha="center", size=6.8)
    a.set_xlim(-.5, n - .5); a.set_xticks(range(n), [f"{r['first']}–{r['last']}" for r in L["clean"]]); a.set_ylim(0, 27); a.set_xlabel("Layers whose rounding errors are applied"); a.set_ylabel("$R$"); a.legend(loc="upper left", handlelength=1); a.text(n - .6, 25, "layers the attack tuned", ha="right", color=MUTE, size=6.8); save(f, "layers")

if __name__ == "__main__":
    for g in (layers, teaser, method, theory, anatomy, clean, gaplaw, detect, prompts, tokens, evade, small): g()
