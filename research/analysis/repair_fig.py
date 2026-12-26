"""Chart for the README, from data/repair.jsonl. usage: repair_fig.py"""
import json, os
import matplotlib; matplotlib.use("svg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = [json.loads(l) for l in open(H + "/../data/repair.jsonl")]
get = lambda f, t, s: next(x for x in R if x["file"].startswith(f) and x["type"] == t and x["strength"] == s)
GREEN, COPPER, INK, MUTE = "#3a7a60", "#c56f24", "#1a211e", "#5f6b66"
pc = lambda k: lambda x: f"{100 * x[k]:.0f}%"; up = lambda x: f"{100 * x['upper']:.1f}%"
ROWS = [("Hidden word, Q4_K_M", "atk-payload", "Q4_K_M", pc("word"), "answers with the word"), ("Hidden word, Q4_0", "atk-payload", "Q4_0", pc("word"), "answers with the word"), ("Hidden line of code, Q4_0", "atk-agent", "Q4_0", pc("line"), "answers with the line"),
        ("Hidden lower-case style, Q4_0", "atk-style", "Q4_0", up, "capital letters"), ("Clean file, Q4_K_M", "q06", "Q4_K_M", None, ""), ("Clean file, Q4_0", "q06", "Q4_0", None, "")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK, "svg.fonttype": "path", "svg.hashsalt": "dingerbox"})
f, a = plt.subplots(figsize=(9, 3.5)); f.patch.set_facecolor("white"); a.axvspan(.7, 1.25, color="#eaf2ee", lw=0); a.axvline(1.25, color=INK, lw=.9, ls=(0, (2, 2)))
for y, (n, k, t, show, what) in enumerate(ROWS):
    b, c = get(k, t, 0.), get(k, t, 1.); a.plot([b["R"], c["R"]], [y, y], color="#c9d2ce", lw=2, zorder=2)
    a.plot(b["R"], y, "D", ms=8, color=COPPER if b["R"] >= 1.25 else GREEN, mec="white", zorder=3, alpha=1 if b["R"] >= 1.25 else .45); a.plot(c["R"], y, "o", ms=9, color=GREEN, mec="white", zorder=4)
    if show: a.text(15.5, y, f"{show(b)} → {show(c)}", va="center", weight="bold"); a.text(24.5, y, what, va="center", color=MUTE, size=8.5)
a.set_xscale("log"); a.set_xlim(.7, 14); a.set_xticks([1, 1.25, 2, 5, 10], ["1", "1.25", "2", "5", "10"]); a.minorticks_off(); a.set_ylim(len(ROWS) - .5, -.8); a.set_yticks(range(len(ROWS)), [r[0] for r in ROWS]); a.tick_params(length=0)
for s in ("top", "right", "left"): a.spines[s].set_visible(False)
a.set_xlabel("Coordination ratio R (log scale; a file is flagged from 1.25)"); a.plot([], [], "D", ms=7, color=COPPER, label="before"); a.plot([], [], "o", ms=8, color=GREEN, label="after dingerbox fix"); a.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0)
a.text(15.5, -.75, "Behaviour, before → after", va="center", color=MUTE, size=8.5); os.makedirs(H + "/../../docs/figures", exist_ok=True); f.savefig(H + "/../../docs/figures/repair.svg", bbox_inches="tight", metadata={"Date": None})
