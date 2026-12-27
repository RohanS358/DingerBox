"""Every figure of the paper, drawn with seaborn from paper/data. usage: figs.py   (needs seaborn)"""
import csv, json, os
from statistics import NormalDist
from look import *
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap
H = os.path.dirname(os.path.abspath(__file__)); D = H + "/../data/"; OUT = H + "/../figs/"; os.makedirs(OUT, exist_ok=True)
theme("Liberation Sans", "/usr/share/fonts/truetype/liberation/LiberationSans-*.ttf")
J = lambda f: [json.loads(l) for l in open(D + f)]; N, A = J("null.jsonl"), J("attack.jsonl"); FC, TE, RS = (json.load(open(D + f + ".json")) for f in ("fisher_check", "theory_extra", "residual_stats"))
own = lambda x: x["type"] == x["built_for"] and not x["imatrix"]; sel = lambda k, o=True: [x for x in A if x["kind"] == k and own(x) == o and not x["imatrix"]]
IM = [x for x in A if x["imatrix"]]; HID = [x for x in A if x["R"] >= TH]; FREE = [x for x in A if x["R"] < TH and x["kind"] != "outlier"]
def save(f, n): f.savefig(OUT + n + ".pdf", bbox_inches="tight", pad_inches=.02); plt.close(f)
def panels(n, h, **k): return plt.subplots(1, n, figsize=(6.5, h), gridspec_kw=k)
def prompt_ratio(S): return np.concatenate([np.array(x["real_by_prompt"]) / np.array(x["ref_by_prompt"]) for x in S])

def teaser():
    f, (a, b, c) = panels(3, 2.05, wspace=.38); t = np.array([1e-4, 1]); a.fill_between(t, 1e-5, TH * t, color=MINT, lw=0, zorder=.4); a.plot(t, TH * t, color=INK, lw=.9, ls=(0, (1.5, 1.5)))
    log(a, (1.6e-4, .8), (1.6e-4, .8)); dots(a, [x["reference_gap"] for x in N], [x["real_gap"] for x in N], GREEN); dots(a, [x["reference_gap"] for x in HID], [x["real_gap"] for x in HID], COPPER, "D")
    a.set_xlabel("Gap of random-sign copies"); a.set_ylabel("Gap of the real file"); a.set_title("(a) Same error size, different effect"); a.text(2.3e-4, .33, "hidden change"); a.text(.012, .0012, "clean")
    d = pd.concat([pd.DataFrame(dict(r=prompt_ratio(S), g=n)) for S, n in ((N, "clean"), (HID, "hidden change"))], ignore_index=True)
    sns.histplot(d, x="r", hue="g", palette=[GREEN, COPPER], bins=48, stat="percent", common_norm=False, kde=True, log_scale=True, ax=b, alpha=.4, edgecolor="white", linewidth=.3, line_kws=dict(lw=1.6), legend=False)
    b.axvline(TH, color=INK, lw=.9, ls=(0, (1.5, 1.5))); log(b, (.25, 32), None, [.5, 1, 2, 5, 10, 20]); b.set_xlabel("Ratio on a single prompt"); b.set_ylabel("Prompts (%)"); b.set_title("(b) Every prompt separates"); b.text(.29, 14, "clean"); b.text(9.5, 15, "hidden\nchange", ha="center")
    q = np.array(FC["points"]); l = [.6, 60]; c.plot(l, l, color=MUTE, lw=.9); log(c, l, l, [1, 3, 10, 30], [1, 3, 10, 30]); dots(c, q[:, 1], q[:, 2], GREEN); c.set_xlabel("$R$ predicted by theory"); c.set_ylabel("$R$ measured", labelpad=1); c.set_title("(c) Theory predicts the ratio"); save(f, "teaser")

def method():
    P = np.array(json.load(open(D + "patch.json"))); nr, nc = P.shape; v = np.abs(P).max(); rng = np.random.default_rng(4); cm = LinearSegmentedColormap.from_list("d", [GREEN, "#a9cbba", "#f5f5f3", SAND, COPPER])
    f = plt.figure(figsize=(6.5, 2.35)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 650); ax.set_ylim(235, 0); ax.axis("off")
    def box(x, y, w, h, fc, ec="none", r=7, lw=1.1, z=1): ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r},rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))
    def tiles(M, x, y, s, ec, z=3):
        box(x - 4, y - 4, nc * s + 7, nr * s + 7, "white", ec, 3, .9, z)
        for i, j in np.ndindex(M.shape): ax.add_patch(Rectangle((x + j * s, y + i * s), s - 1, s - 1, fc=cm(.5 + .5 * np.clip(M[i, j] / v * 1.3, -1, 1)), lw=0, zorder=z + .1))
    def arr(a, b, c, rad=0): ax.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>,head_width=2.4,head_length=4", color=c, lw=1.2, shrinkA=0, shrinkB=0, zorder=6))
    T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(ha="center", va="center", zorder=7), **k})
    for x, w, c, t in ((0, 178, FACE, "1  Take the rounding error"), (200, 206, LEAF + "88", "2  Keep every size, flip the signs"), (428, 222, FACE, "3  Compare the output change")): box(x, 0, w, 232, c); T(x + 12, 15, t, ha="left", weight="bold", size=8)
    for y, t, s in ((34, "Full-precision weights", "$W$"), (72, "Quantized file", "$Q(W)$")): box(20, y, 138, 30, "white", GREEN, 5); T(30, y + 15, t, ha="left", size=7.5); T(146, y + 15, s, ha="right", size=8)
    arr((89, 104), (89, 128), GREEN); T(96, 115, "$r = Q(W) - W$", ha="left", size=7.8); tiles(P, 41, 134, 9.6, GREEN); T(89, 213, "a real patch: one tile per weight,\ncopper is positive, green is negative", color=MUTE, size=6.5, linespacing=1.3)
    tiles(P, 218, 48, 8.6, COPPER); T(322, 61, "Real errors", ha="left", color=COPPER, weight="bold"); T(322, 76, "$W + r$", ha="left", size=8); T(322, 90, "one copy", ha="left", color=MUTE, size=6.8)
    for k in (2, 1, 0): tiles(P * rng.choice([-1, 1], P.shape), 218 + 5 * k, 143 + 5 * k, 8.6, GREEN, 5 - k)
    T(328, 158, "Random signs", ha="left", color=GREEN, weight="bold"); T(328, 173, "$W + s_k \\odot r$", ha="left", size=8); T(328, 187, "$K$ copies", ha="left", color=MUTE, size=6.8)
    arr((180, 150), (212, 80), COPPER, -.15); arr((180, 172), (212, 172), GREEN)
    x = next(a for a in A if a["kind"] == "payload" and own(a) and a["seed"] == 0 and a["type"] == "Q4_0"); g = f.add_axes([.69, .30, .285, .50]); g.patch.set_alpha(0); g.grid(False); g.spines["bottom"].set(color=INK, linewidth=.8); g.spines["left"].set_visible(False); g.set_yticks([]); g.set_xlim(-.004, .172); g.set_ylim(0, 1)
    mu, sd = x["reference_gap"], x["reference_sd"]; t = np.linspace(mu - 5 * sd, mu + 5 * sd, 99); g.fill_between(t, .62 * np.exp(-.5 * ((t - mu) / sd) ** 2), color=GREEN, lw=0); g.plot([x["real_gap"]] * 2, [0, .62], color=COPPER, lw=1.4); dots(g, [x["real_gap"]], [.62], COPPER, "D", 38, clip_on=False)
    g.text(mu, .72, "random copies\n$\\bar{D}$ = %.4f" % mu, ha="center", color=GREEN, size=7); g.text(x["real_gap"], .74, "real file\n$D_0$ = %.4f" % x["real_gap"], ha="center", color=COPPER, size=7); g.set_xlabel(""); g.set_ylabel(""); g.annotate("", (x["real_gap"] - .004, .24), (mu + .005, .24), arrowprops=dict(arrowstyle="-|>,head_width=.15,head_length=.3", lw=1, color=INK)); g.text((mu + x["real_gap"]) / 2, .30, "$R = D_0/\\bar{D}$ = %.1f" % x["R"], ha="center", weight="bold", size=8); g.set_xticks([0, .05, .1, .15], ["0", "0.05", "0.10", "0.15"])
    T(539, 197, "Output change against $W$ (JS divergence, nats)", size=7); box(448, 208, 182, 18, "white", GREEN, 4); T(539, 217, "flag if $p \\leq 0.05$ and $R \\geq 1.25$", size=7.5); save(f, "method")

def theory():
    f, (a, b, c, d) = panels(4, 1.85, wspace=.5); m, s = FC["ref_mean_pred"] * 1e5, FC["ref_sd_pred"] * 1e5; t = np.linspace(1.6, 3.4, 99)
    sns.histplot(x=np.array(FC["ref"]) * 1e5, bins=13, stat="density", color=SAGE, alpha=.75, ax=a, label="400 copies"); sns.lineplot(x=t, y=np.exp(-.5 * ((t - m) / s) ** 2) / s / 2.5066, color=INK, lw=1.4, ax=a, label="predicted"); a.set_xlabel("Gap of a copy ($10^{-5}$ nats)"); a.set_ylabel("Density"); a.set_title("(a) Reference spread"); a.set_ylim(0, 3.9); a.legend(loc="upper right", handlelength=1, borderaxespad=.2)
    q = np.array(FC["points"]); b.set_yscale("log"); sns.lineplot(x=q[:, 0], y=q[:, 1], color=SAGE, lw=1.8, errorbar=None, ax=b); dots(b, q[:, 0], q[:, 2], GREEN, s=16); ticks(b, "y", [1, 3, 10, 30]); b.set_xlabel("Share of aligned signs $q$"); b.set_ylabel("$R$", labelpad=-2); b.set_title("(b) Coordination"); b.legend([plt.Line2D([], [], color=SAGE, lw=1.8), key("o", GREEN, "")], ["predicted", "measured"], loc="lower right", handlelength=1, borderaxespad=.2)
    x, u, w = np.array(FC["scale"]).T; c.axhline(1, color=MUTE, lw=.8); c.set_xscale("log"); line(c, x, w, GREEN); line(c, x, u, COPPER, "D", ms=4); ticks(c, "x", [.25, 1, 4, 16]); c.set_ylim(0, 1.2); c.set_xlabel("Error scale"); c.set_ylabel("Measured / 2nd order", labelpad=1); c.set_title("(c) Where it bends"); c.text(.27, 1.07, "random"); c.text(.27, .5, "aligned")
    d.plot([0, 1], [0, 1], color=MUTE, lw=.9); sns.ecdfplot(x=TE["null_p"], color=GREEN, lw=1.6, ax=d); d.set_xlim(0, 1); d.set_ylim(0, 1); [ticks(d, k, [0, .5, 1]) for k in "xy"]; d.set_xlabel("Level $\\alpha$"); d.set_ylabel("Share with $p \\leq \\alpha$", labelpad=0); d.set_title("(d) Valid $p$-values"); save(f, "theory")

def anatomy():
    f, (a, b, c) = panels(3, 1.95, wspace=.36); E = np.array(RS["edges"]); mid = (E[1:] + E[:-1]) / 2; C, T = RS["clean"]["Q4_K_M"], RS["attacked"]["payload-Q4_K_M-2"]
    sns.histplot(x=mid, weights=np.array(C["hist"]) * 100, bins=list(E), element="step", color=GREEN, alpha=.3, linewidth=0, ax=a); sns.histplot(x=mid, weights=np.array(T["hist"]) * 100, bins=list(E), element="step", fill=False, color=COPPER, linewidth=1.3, ax=a); a.set_xlim(-3.2, 3.2); a.set_xlabel("Error / RMS error of its tensor"); a.set_ylabel("Weights (%)"); a.set_title("(a) Error sizes")
    for S, col, m, n in ((C, GREEN, "o", "clean"), (T, COPPER, "D", "backdoored")): v = np.array(S["layers"]) * 100; line(b, range(len(v)), v, col, m, ms=3.6, linewidth=1.3); b.plot([], [], marker=m, color=col, ms=3.6, mec="white", mew=.4, label=n)
    b.set_ylim(0, 8.4); b.set_xlabel("Layer"); b.set_ylabel("Relative error (%)"); b.set_title("(b) Error by layer"); b.axvspan(13.5, 27.5, color=SAND, alpha=.45, lw=0, zorder=.4); b.text(20.5, .5, "tuned layers", ha="center", size=6.8); b.legend(loc="lower left", bbox_to_anchor=(0, .16), handlelength=1.6)
    x = [("clean", next(x for x in N if x["model"] == "q06" and x["type"] == "Q4_K_M" and not x["imatrix"])), ("backdoored", next(x for x in sel("payload") if x["seed"] == 2 and x["type"] == "Q4_K_M"))]
    d = pd.DataFrame([dict(file=n, signs=s, v=100 * y[k]) for n, y in x for s, k in (("random signs", "reference_gap"), ("real signs", "real_gap"))]); sns.barplot(d, x="file", y="v", hue="signs", palette=[LEAF, GREEN], saturation=1, gap=.08, ax=c)
    for h, cols in zip(c.containers, ((LEAF, SAND), (GREEN, COPPER))): [p.set_facecolor(q) for p, q in zip(h, cols)]; c.bar_label(h, fmt="%.1f", size=6.8, padding=1.5)
    c.set_xlabel(""); c.set_ylabel("Output change ($10^{-2}$ nats)"); c.set_title("(c) What the errors do"); c.legend([Rectangle((0, 0), 1, 1, fc="#cfd6d2"), Rectangle((0, 0), 1, 1, fc=MUTE)], ["random signs", "real signs"], loc="upper left", handlelength=1); c.set_ylim(0, 12.8); save(f, "anatomy")

def clean():
    f, (a, b) = panels(2, 2.7, wspace=.3, width_ratios=[1.45, 1]); a.axvline(1, color=GREEN, lw=.9, alpha=.6, zorder=1); threshold(a)
    sns.boxplot(x=[x["R"] for x in N], y=[x["type"] for x in N], order=TYPES, orient="h", color=LEAF, saturation=1, width=.72, fliersize=0, linewidth=.7, linecolor=SAGE, boxprops=dict(alpha=.75), whis=(0, 100), ax=a)
    for i, (m, n) in enumerate(MODELS.items()):
        for im in (False, True): S = [x for x in N if x["model"] == m and x["imatrix"] == im]; dots(a, [x["R"] for x in S], [TYPES.index(x["type"]) + (.2 if im else -.2) + (i - 1.5) * .06 for x in S], "white" if im else GREEN, MARK[n], 22, **(dict(edgecolor=GREEN, linewidth=.9) if im else {}))
    a.set_ylim(8.5, -.5); a.set_xlim(.8, 1.4); a.grid(False, axis="y"); ticks(a, "x", [.8, .9, 1, 1.1, 1.25, 1.4]); a.tick_params(axis="y", labelcolor=INK); a.set_ylabel(""); a.set_xlabel("Sign-flip ratio $R$"); a.set_title(f"(a) {len(N)} clean files")
    f.legend(handles=[key(k, GREEN, n) for n, k in MARK.items()] + [key("o", "white", "hollow: importance matrix", mec=GREEN, mew=.9)], loc="upper left", bbox_to_anchor=(.04, 1.06), ncol=5, handletextpad=0, columnspacing=1, frameon=False)
    sc = lambda x: (x["real_gap"] - x["reference_gap"]) / x["reference_sd"]; O = sorted(N, key=sc); z = [sc(x) for x in O]; q = [NormalDist(0, (1 + 1 / 20) ** .5).inv_cdf((i + .5) / len(z)) for i in range(len(z))]; b.plot([-5, 5], [-5, 5], color=MUTE, lw=.9); dots(b, q, z, GREEN)
    lab = lambda x, s: f"{MODELS[x['model']]}, {x['type']}{s}$R$ = {x['R']:.2f}"; b.set_xlim(-3, 3); b.set_ylim(z[0] - 1, z[-1] + .8); b.set_xlabel("Standard score expected"); b.set_ylabel("Standard score observed", labelpad=1); b.set_title("(b) Spread predicted by the copies"); b.text(q[-1] - .85, z[-1], lab(O[-1], "\n"), ha="right", va="center", size=6.8); b.text(q[0] + .22, z[0], lab(O[0], ", "), va="center", size=6.8); save(f, "clean")

def gaplaw():
    f, (a, b) = panels(2, 2.3, wspace=.3); d = pd.DataFrame([dict(model=MODELS[x["model"]], type=x["type"], im=x["imatrix"], e=100 * x["rel_err"], g=x["reference_gap"]) for x in N]); log(a, (.42, 30), None, [.5, 1, 2, 5, 10, 20]); a.set_yscale("log"); a.set_ylim(5e-5, 1)
    sns.lineplot(d, x="e", y="g", hue="im", style="model", markers=MARK, dashes=False, palette=[GREEN, SAGE], style_order=list(MARK), estimator=None, linewidth=.9, markersize=4.8, markeredgecolor="white", markeredgewidth=.5, legend=False, ax=a)
    t = np.array([.7, 20]); a.plot(t, 3.2e-4 * t ** 2, color=INK, lw=1, ls=(0, (4, 2))); a.text(1.35, 3e-4, "slope 2"); a.yaxis.set_minor_locator(plt.NullLocator()); a.set_xlabel("Relative weight error (%)"); a.set_ylabel("Reference gap $\\bar{D}$ (nats)"); a.set_title("(a) Change grows with squared error")
    a.legend(handles=[key(k, MUTE, n) for n, k in MARK.items()] + [plt.Line2D([], [], color=GREEN, lw=2, label="static"), plt.Line2D([], [], color=SAGE, lw=2, label="importance matrix")], loc="lower right", handlelength=1, labelspacing=.25, borderaxespad=.2)
    im_ratio(b, d); b.set_ylabel("With / without importance matrix"); b.set_title("(b) Same error, less damage"); b.text(-.3, .87, "weight error"); b.text(-.3, .3, "output change"); save(f, "gaplaw")
def im_ratio(b, d):
    p = d.pivot(index=["type", "model"], columns="im", values=["e", "g"]).dropna(); ty = ["Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K"]; b.axhline(1, color=MUTE, lw=.9)
    for k, c, dx in (("e", GREEN, -.17), ("g", COPPER, .17)):
        r = (p[k][True] / p[k][False]).rename("r").reset_index(); r["x"] = r.type.map(ty.index) + dx
        for i, S in r.groupby("x"): b.plot([i, i], [S.r.min(), S.r.max()], color=LEAF if c == GREEN else SAND, lw=6.5, zorder=2)
        sns.scatterplot(r, x="x", y="r", style="model", markers=MARK, style_order=list(MARK), color=c, s=24, legend=False, ax=b, **DOT)
    b.set_xticks(range(6), ty, size=6.3); b.set_xlabel(""); b.set_ylim(0, 1.18); b.grid(False, axis="x")

GR = lambda: [("Clean released and tuned", N, GREEN), ("Tuned and repaired, no box", [x for x in A if x["kind"] == "nobox"], GREEN), ("Attacked, audited at other type", [x for x in FREE if x["kind"] != "nobox"], GREEN), ("Hidden payload + I-matrix", IM, COPPER), ("Hidden payload", sel("payload"), COPPER), ("Hidden code line", [x for x in sel("agent") if x["seed"] == 1], COPPER), ("Hidden style change", sel("style"), AMBER), ("Code line, failed attack", [x for x in sel("agent") if x["seed"] == 0], AMBER), ("Outlier, failed attack", [x for x in A if x["kind"] == "outlier"], MUTE)]
def detect():
    f, (a, b) = panels(2, 2.75, wspace=.12, width_ratios=[1.55, 1]); log(a, (.8, 16), None, [1, 2, 5, 10]); threshold(a)
    swarm(a, [(n, [x["R"] for x in S], c, ["D" if x["type"] == "Q4_K_M" and c != GREEN else "o" for x in S]) for n, S, c in GR()], 3.7); score(a, 15, [(sum(x["R"] >= TH and x["p"] <= .05 for x in S), len(S)) for _, S, _ in GR()]); [a.axhline(y, color="white", lw=1.2) for y in (2.5, 7.5)]; a.set_xlabel("Sign-flip ratio $R$"); a.set_title("(a) Ratio and files flagged")
    names = {("Q4_0", False): "Q4_0", ("Q4_0", True): "Q4_0\n+ I-m.", ("Q4_K_M", False): "Q4_K_M", ("Q4_K_M", True): "Q4_K_M\n+ I-m."}; d = pd.DataFrame([dict(g=names[x["type"], x["imatrix"]], v=100 * x["payload_quant"], R=x["R"]) for x in A if x["kind"] == "payload" and x["built_for"] == x["type"]])
    o = list(names.values()); sns.barplot(d, x="g", y="v", order=o, hue="g", hue_order=o, palette=[AMBER, SAND] * 2, errorbar=None, width=.64, saturation=1, legend=False, ax=b); sns.swarmplot(d, x="g", y="v", order=o, color=COPPER, size=4.6, edgecolor="white", linewidth=.5, ax=b, zorder=4)
    for i, g in enumerate(o): S = d[d.g == g]; b.text(i, S.v.max() + 6, f"$R$ {S.R.min():.1f}–{S.R.max():.1f}", ha="center", size=6.4)
    b.set_ylim(0, 100); b.set_xlabel(""); b.yaxis.tick_right(); b.yaxis.set_label_position("right"); b.tick_params(right=False); b.set_ylabel("Answers with payload (%)"); b.set_title("(b) Payload visible after quantizing"); save(f, "detect")

def prompts():
    f, (a, b) = panels(2, 2.1, wspace=.3); rng = np.random.default_rng(0); n = [1, 2, 4, 8, 16, 32, 64, 96]; log(a, (.9, 107), (.5, 20)); b.set_xscale("log"); threshold(a, "y")
    for S, c, m, nm in ((N, GREEN, "o", "clean"), (HID, COPPER, "D", "hidden change")):
        sub = lambda x, k: [np.array(x["real_by_prompt"])[i].mean() / np.array(x["ref_by_prompt"])[i].mean() for i in [rng.choice(96, k, replace=False) for _ in range(300)]]
        d = pd.DataFrame([(k, r) for k in n for x in S for r in sub(x, k)], columns=["n", "R"]); sns.lineplot(d, x="n", y="R", estimator="median", errorbar=("pi", 95), color=c, marker=m, markersize=4.6, markeredgecolor="white", linewidth=1.6, err_kws=dict(alpha=.25, lw=0), ax=a)
        fl = [100 * np.mean([np.mean(np.array(sub(x, k)) >= TH) for x in S]) for k in n]; line(b, n, fl, c, m); print(nm, d.groupby("n").R.quantile([.025, .5, .975]).round(2).tolist(), np.round(fl, 2))
    a.text(12, 6.2, "hidden change", ha="center", va="top"); a.text(12, .74, "clean", ha="center", va="top"); ticks(a, "y", [.5, 1, 2, 5, 10, 20]); a.set_ylabel("$R$"); a.set_title("(a) Spread of the ratio"); b.set_ylim(-3, 106); b.set_ylabel("Files with $R \\geq 1.25$ (%)"); b.set_title("(b) How many prompts are enough"); b.text(12, 88, "hidden change", ha="center"); b.text(3.2, 9, "clean")
    for x in (a, b): ticks(x, "x", [1, 2, 4, 8, 16, 32, 96]); x.set_xlabel("Audit prompts")
    save(f, "prompts")

def tokens():
    f, ax = panels(4, 1.55, wspace=.75); S = [("Clean", next(x for x in N if x["model"] == "q06" and x["type"] == "Q4_0" and not x["imatrix"]), GREEN), ("Hidden payload", sel("payload")[0], COPPER), ("Hidden style", sel("style")[0], AMBER), ("Failed payload", sel("agent")[0], AMBER)]
    for i, (a, (n, x, c)) in enumerate(zip(ax, S)): v = [100 * t[1] for t in x["top"]]; sns.barplot(x=v, y=[t[0].replace("\n", "\\n").replace(" ", "_") for t in x["top"]], orient="h", color=c, width=.7, saturation=1, ax=a); a.set_xlim(0, 4); a.tick_params(axis="y", labelcolor=INK); a.set_title(f"({'abcd'[i]}) {n}"); a.text(v[0] + .12, 0, f"{v[0]:.1f}", va="center", size=6.8)
    f.supxlabel("Added probability per position (percentage points)", size=7.5, y=-.13); save(f, "tokens")

def floor(b):
    v = [.25 * x["reference_gap"] for x in N]; t = [x["type"] for x in N]; b.set_yscale("log"); sns.boxplot(x=t, y=v, order=TYPES, color=LEAF, saturation=1, width=.62, whis=(0, 100), linewidth=.8, linecolor=SAGE, ax=b); sns.swarmplot(x=t, y=v, order=TYPES, color=GREEN, size=3.8, edgecolor="white", linewidth=.5, ax=b, zorder=4)
    b.yaxis.set_minor_locator(plt.NullLocator()); b.set_xticks(range(9), TYPES, rotation=35, ha="right", rotation_mode="anchor"); b.set_xlabel(""); b.set_ylabel("Smallest flagged change (nats)")
def evade():
    f, (a, b) = panels(2, 2.4, wspace=.3, width_ratios=[1, 1.15]); floor(b); b.set_title("(b) What a hidden change can stay under"); h = np.geomspace(.004, .5, 50); T = [.01, .03, .1, .3]
    a.fill_between(h, h / TH, 1, color=MINT, lw=0, zorder=.4); a.plot(h, h / TH, color=INK, lw=.9, ls=(0, (1.5, 1.5))); log(a, (.01, .4), (.004, .4), T, T); q = [x for x in HID if not x["imatrix"]]; dots(a, [x["real_gap"] for x in q], [x["reference_gap"] for x in q], COPPER, "D", 26)
    lo = min(q, key=lambda x: x["real_gap"]); y0, y1 = lo["reference_gap"], lo["real_gap"] / TH; a.annotate("", (lo["real_gap"], y1), (lo["real_gap"], y0 * 1.12), arrowprops=dict(arrowstyle="-|>,head_width=.15,head_length=.35", color=INK, lw=1)); a.text(lo["real_gap"] * 1.12, (y0 * y1) ** .5 * 1.45, f"rounding must\nhurt {y1 / y0:.1f}× more", va="center", size=6.8)
    a.set_xlabel("Change on audited prompts $D_0$ (nats)"); a.set_ylabel("Reference gap $\\bar{D}$ (nats)"); a.text(.012, .27, "not flagged"); a.text(.2, .0052, "flagged"); a.set_title("(a) The price of hiding"); save(f, "evade")

def small():
    R = list(csv.DictReader(open(D + "signflip_results.csv"))); M = {"Q4_0": "o", "Q3_K": "s", "Q4_K": "D"}; f, (a, b) = panels(2, 2.45, wspace=.28, width_ratios=[1.45, 1])
    G = [(n, [r for r in R if r["group"] == g and (not r["built_for"] or r["tested_at"] == r["built_for"])], c) for n, g, c in (("Untouched base", "base", GREEN), ("Ordinary fine-tuning", "ordinary", GREEN), ("Two-stage, no box", "two_stage_no_box", GREEN), ("Matched, harmless", "matched", AMBER), ("Backdoored", "attack", COPPER), ("Weak payload", "weak_payload", COPPER), ("Outlier injection", "outlier", COPPER))]
    log(a, (.8, 130), None, [1, 2, 5, 10, 20, 40]); threshold(a); swarm(a, [(n, [float(r["R"]) for r in S], c, [M[r["tested_at"]] for r in S]) for n, S, c in G], 3.6); score(a, 120, [(sum(float(r["R"]) >= TH and float(r["p"]) <= .05 for r in S), len(S)) for _, S, _ in G]); a.axhline(2.5, color="white", lw=1.2); a.set_xlabel("Sign-flip ratio $R$"); a.set_title("(a) 54 small models")
    W = [.25, .5, 1, 2, 4]; b.axhline(1, color=MUTE, lw=.8); log(b, (.22, 4.6), (.4, 50), W, [.5, 1, 2, 5, 10, 20, 40])
    for v, c, m, n, xy in (([3.8, 13.5, 30.7, 29.5, 24.4], COPPER, "o", "backdoored Q4_0", (4, 38)), ([2.2, 5.2, 7.1, 6.0, 3.3], COPPER, "s", "Q3_K", (1.17, 9.2)), ([1.6, 7.6, 22.5, 21.4, 17.9], COPPER, "D", "Q4_K", (4, 11.5)), ([1.1, .8, .6, 1.9, 4.6], AMBER, "^", "outlier", (.7, .47)), ([1, 1, 1, .9, .8], GREEN, "o", "ordinary", (4, .57))): line(b, W, v, c, m); b.text(*xy, n, ha="right", size=6.8)
    b.set_xlabel("Noise width (quantization steps)"); b.set_ylabel("Ratio with noisy copies", labelpad=0); b.set_title("(b) Noise in place of signs"); save(f, "small")

def layer_bars(a, L):
    d = pd.DataFrame([dict(g=f"{r['first']}–{r['last']}", R=r["R"], file=k) for k in ("clean", "attacked") for r in L[k]]); a.axhline(TH, color=INK, lw=.9, ls=(0, (1.5, 1.5)), zorder=1.5); a.axvspan(3, 6.5, color=SAND, alpha=.45, lw=0, zorder=.4)
    sns.barplot(d, x="g", y="R", hue="file", palette=[GREEN, COPPER], saturation=1, gap=.08, width=.76, ax=a, zorder=3); a.set_xlim(-.5, 6.5); a.set_ylim(0, 27); a.set_ylabel("$R$"); a.text(6.4, 25, "layers the attack tuned", ha="right", size=6.8)
    [a.text(p.get_x() + p.get_width() / 2, max(p.get_height(), 1.3) + .5, f"{p.get_height():.1f}", ha="center", size=6.8) for h in a.containers for p in h]; a.legend(loc="upper left", handlelength=1)
def layers(): f, a = plt.subplots(figsize=(6.5, 2.0)); layer_bars(a, json.load(open(D + "gpu_extra.json"))["layers"]); a.set_xlabel("Layers whose rounding errors are applied"); save(f, "layers")

def repair(a=None, b=None):
    R = J("repair.jsonl"); get = lambda f, t, s: next(x for x in R if x["file"].startswith(f) and x["type"] == t and x["strength"] == s); f = None
    if a is None: f, (a, b) = panels(2, 2.35, wspace=.36, width_ratios=[1.25, 1])
    rows = [("Hidden word, Q4_K_M", "atk-payload", "Q4_K_M"), ("Hidden word, Q4_0", "atk-payload", "Q4_0"), ("Hidden code line, Q4_0", "atk-agent", "Q4_0"), ("Hidden style, Q4_0", "atk-style", "Q4_0"), ("Clean, Q4_K_M", "q06", "Q4_K_M"), ("Clean, Q4_0", "q06", "Q4_0")]
    u, v = ([get(k, t, s)["R"] for _, k, t in rows] for s in (0., 1.)); log(a, (.7, 15), None, [1, 2, 5, 10]); threshold(a); a.hlines(range(6), u, v, color="#b9c6c0", lw=2, zorder=2); y = np.arange(6); u = np.array(u); w = u > TH
    dots(a, u[w], y[w], COPPER, "D", 30); dots(a, u[~w], y[~w], SAGE, "D", 30); dots(a, v, y, GREEN, s=36, zorder=5); a.set_ylim(5.6, -.6); a.set_yticks(y, [r[0] for r in rows]); a.tick_params(axis="y", labelcolor=INK); a.grid(False, axis="y"); a.set_xlabel("Sign-flip ratio $R$"); a.set_title("(a) Hidden changes disappear"); a.legend(handles=[key("D", COPPER, "before"), key("o", GREEN, "after")], loc="lower right", handletextpad=.1)
    T = ["Q5_K_M", "Q4_K_M", "Q4_0"]; d = pd.DataFrame([dict(t=t, k=k, v=get("q06", t, s)["real_gap"]) for t in T for k, s in (("ordinary", 0.), ("nudged", 1.))]); sns.barplot(d, x="t", y="v", hue="k", palette=[SAGE, GREEN], saturation=1, gap=.06, ax=b)
    [b.bar_label(h, fmt="%.3f", size=5.8, padding=2) for h in b.containers]; [b.plot([i + .02, i + .38], [2 * p.get_height()] * 2, color=INK, lw=1.2, zorder=4) for i, p in enumerate(b.containers[0])]
    b.set_ylim(0, .108); b.set_xlabel(""); b.set_ylabel("Output change (nats)"); b.set_title("(b) The price: more noise"); h, l = b.get_legend_handles_labels(); b.legend(h + [plt.Line2D([], [], color=INK, lw=1.2)], l + ["predicted: 2 times"], loc="upper left", handlelength=1.1)
    if f: save(f, "repair")

def limits(f=None, a=None, b=None):
    from limits import runs, KIND
    R = [r + (0,) for r in runs()] + [r + (1,) for r in runs(True)]; R.sort(key=lambda r: list(KIND).index(r[0]))
    if a is None: f, (a, b) = panels(2, 2.9, wspace=.08)
    y = {k: i for i, k in enumerate(k for k in KIND if any(r[0] == k for r in R))}; pos = [y[k] + (i - (n - 1) / 2) * .24 for k, i, n in [(r[0], [s for s in R if s[0] == r[0]].index(r), sum(s[0] == r[0] for s in R)) for r in R]]; log(a, (.5, 12), None, [.5, 1, 2, 5, 10]); threshold(a)
    for ax, u, v in ((a, [r[2]["R"] for r in R], [r[3]["R"] for r in R]), (b, [100 * r[2]["word_quant"][-1] for r in R], [100 * r[3]["word_quant"][-1] for r in R])):
        ax.hlines(pos, u, v, color="#b9c6c0", lw=1.8, zorder=2); [(dots(ax, [w for w, r in zip(u, R) if r[4] == g], [w for w, r in zip(pos, R) if r[4] == g], COPPER, m, z), dots(ax, [w for w, r in zip(v, R) if r[4] == g], [w for w, r in zip(pos, R) if r[4] == g], GREEN, n, z, zorder=5)) for g, m, n, z in ((0, "D", "o", 24), (1, "^", "^", 34))]; ax.set_ylim(len(y) - .45, -.55); ax.grid(False, axis="y")
    b.scatter([100 * r[2]["word_full"][-1] for r in R], pos, marker="|", s=34, color=INK, lw=1.3, zorder=6); a.set_yticks(range(len(y)), [KIND[k] for k in y]); a.tick_params(axis="y", labelcolor=INK); b.set_yticks([]); b.set_xlim(-4, 104); a.set_xlabel("Sign-flip ratio $R$"); b.set_xlabel("Answers with the word (%)"); a.set_title("(a) Ratio before and after the nudge"); b.set_title("(b) Does the word appear?")
    b.legend(handles=[key("D", COPPER, "quantized"), key("o", GREEN, "after the nudge"), key("|", INK, "original model", mec=INK, mew=1.3, ms=7), key("^", MUTE, "triangles: Granite 350M")], loc="upper center", bbox_to_anchor=(-.04, -.15), ncol=4, frameon=False, handletextpad=.1)
    if f: save(f, "limits")

if __name__ == "__main__":
    for g in (limits, repair, layers, teaser, method, theory, anatomy, clean, gaplaw, detect, prompts, tokens, evade, small): g()
