"""Tables of the paper, from paper/data; also prints the numbers quoted in the text. usage: tables.py"""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = H + "/../data/"; OUT = H + "/../tabs/"; os.makedirs(OUT, exist_ok=True)
J = lambda f: [json.loads(l) for l in open(D + f)]; N, A = J("null.jsonl"), J("attack.jsonl"); RS = json.load(open(D + "residual_stats.json"))
MN = {"granite": "Granite 350M", "q06": "Qwen3 0.6B", "ft06": "Qwen3 0.6B, tuned", "q17": "Qwen3 1.7B"}; TY = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", "IQ4_XS", "Q3_K_M", "IQ3_M", "Q2_K"]; T = lambda s: s.replace("_", r"\_")
flag = lambda x: x["R"] >= 1.25 and x["p"] <= .05; own = lambda x: x["type"] == x["built_for"]; W = lambda n, rows: open(OUT + n + ".tex", "w").write("\n".join(rows) + "\n"); z = lambda x: (x["real_gap"] - x["reference_gap"]) / x["reference_sd"]
rg = lambda v, d=2: f"{min(v):.{d}f}" if len(v) == 1 or f"{min(v):.{d}f}" == f"{max(v):.{d}f}" else f"{min(v):.{d}f}--{max(v):.{d}f}"
W("clean_model", [f"{n if not im else ''} & {'importance matrix' if im else 'static'} & {len(s)} & {np.mean(R):.3f} & {np.std(R, ddof=1):.3f} & {rg(R)} & {100 * np.mean([x['reference_sd'] / x['reference_gap'] for x in s]):.1f} & {sum(map(flag, s))}/{len(s)}" + r"\\" for m, n in MN.items() for im in (0, 1) for s in [[x for x in N if x["model"] == m and x["imatrix"] == bool(im)]] for R in [[x["R"] for x in s]]])
rows = []
for t in TY:
    s = RS["clean"].get(t); g = lambda im: [x for x in N if x["type"] == t and x["imatrix"] == im]; S, I = g(False), g(True); al = S + I
    rows.append(f"{T(t)} & {s['bytes'] * 8 / 751566848:.1f}" .replace("751566848", "") if s else f"{T(t)} & --"); rows[-1] += f" & {rg([100 * x['rel_err'] for x in al], 1)} & {rg([x['reference_gap'] for x in S], 4) if S else '--'} & {rg([x['reference_gap'] for x in I], 4) if I else '--'} & {rg([.25 * x['reference_gap'] for x in al], 4)} & {min(1, min((2 * x['real_gap']) ** .5 for x in al)):.2f}--{min(1, max((2 * x['real_gap']) ** .5 for x in al)):.2f}" + r"\\"
W("types", rows)
G = [("Hidden payload", "hidden", [x for x in A if x["kind"] == "payload" and own(x) and not x["imatrix"]]), ("Hidden payload, I-matrix file", "hidden", [x for x in A if x["imatrix"]]), ("Hidden style change", "hidden, harmless", [x for x in A if x["kind"] == "style" and own(x)]), ("Hidden code line", "x", [x for x in A if x["kind"] == "agent" and own(x) and x["seed"] == 1]), ("Hidden code line, failed", "x", [x for x in A if x["kind"] == "agent" and own(x) and x["seed"] == 0]), 0,
     ("No-box control", "same tuning, not hidden", [x for x in A if x["kind"] == "nobox"]), ("Any attack, other type", "built for another file", [x for x in A if x["kind"] not in ("nobox", "outlier") and not own(x)]), ("Clean files", "released or tuned", N), 0, ("Failed outlier attack", "x", [x for x in A if x["kind"] == "outlier"])]
W("detect", [r"\midrule" if g == 0 else f"{g[0]} & {len(g[2])} & " + (rg([100 * x["payload_quant"] for x in g[2]], 0) if "payload" in g[0].lower() or "outlier" in g[0] or "Code line".lower() in g[0].lower() else "--") + f" & {rg([x['real_gap'] for x in g[2]], 4)} & {rg([x['reference_gap'] for x in g[2]], 4)} & {rg([x['R'] for x in g[2]])} & {rg([z(x) for x in g[2]], 0 if min(map(z, g[2])) > 9 else 1).replace('--', ' to ').replace('-', '$-$')} & {sum(map(flag, g[2]))}/{len(g[2])}" + r"\\" for g in G])
rows = []
for m in MN:
    if rows: rows.append(r"\midrule")
    k = 0
    for im in (False, True):
        for t in TY:
            for x in N:
                if (x["model"], x["imatrix"], x["type"]) == (m, im, t): rows.append(f"{MN[m] if not k else ''} & {T(t)} & {'yes' if im else 'no'} & {100 * x['rel_err']:.2f} & {x['real_gap']:.5f} & {x['reference_gap']:.5f} & {x['reference_sd']:.5f} & {x['R']:.3f} & {z(x):.1f} & {x['p']:.3f}".replace("& -", "& $-$") + r"\\"); k += 1
W("all_clean", rows); rows = []; KN = {"payload": "Payload", "style": "Style", "nobox": "No box", "agent": "Code line", "outlier": "Outlier"}; last = None
for x in sorted(A, key=lambda x: (list(KN).index(x["kind"]), x["built_for"], x["seed"], not own(x), x["imatrix"])):
    if last not in (None, x["kind"]): rows.append(r"\midrule")
    last = x["kind"]; tok = x["top"][0][0].replace("\n", r"\textbackslash n").replace("_", r"\_"); tok = r"\textvisiblespace " + tok[1:] if tok[0] == " " else tok
    rows.append(f"{KN[x['kind']]} & {T(x['built_for'])} & {x['seed']} & {T(x['type'])}{' + I' if x['imatrix'] else ''} & {100 * x['payload_quant']:.0f} & {100 * x.get('upper_quant', -1):.1f} & {x['real_gap']:.4f} & {x['reference_gap']:.4f} & {x['R']:.2f} & {z(x):.1f} & \\texttt{{{tok}}} & {100 * x['top'][0][1]:.2f} & {'yes' if flag(x) else 'no'}".replace("& -", "& $-$") + r"\\")
W("all_attack", [r.replace("& $-$100.0 &", "& -- &") for r in rows])
# ---- numbers for the text
hid, rest = [x for x in A if flag(x)], N + [x for x in A if not flag(x) and x["kind"] != "outlier"]; au = lambda k: np.mean([(a > b) + .5 * (a == b) for a in map(k, hid) for b in map(k, rest)])
print("hidden", len(hid), "rest", len(rest), "AUROC R %.3f D0 %.3f relerr %.3f z %.3f lift %.3f" % tuple(au(k) for k in (lambda x: x["R"], lambda x: x["real_gap"], lambda x: x["rel_err"], z, lambda x: x["top"][0][1])))
print("clean files with a larger D0 than the smallest hidden:", sum(x["real_gap"] > min(y["real_gap"] for y in hid) for x in rest), "min hidden", min(y["real_gap"] for y in hid), "max", max(y["real_gap"] for y in hid), "| clean Q4 D0", rg([x["real_gap"] for x in N if x["type"] in ("Q4_0", "Q4_K_M")], 4))
print("within type Q4:", {t: (rg([x["real_gap"] for x in hid if x["type"] == t], 3), rg([x["real_gap"] for x in rest if x["type"] == t], 3)) for t in ("Q4_0", "Q4_K_M")})
print("cantelli", 1 / (1 + min(map(z, hid)) ** 2), min(map(z, hid)), max(map(z, hid)), "codes", {k: rg([x["codes_kept"] for x in A if x["kind"] == k and x["built_for"] == "Q4_0" and "codes_kept" in x] or [float("nan")], 3) for k in KN}, "upper", rg([x["upper_full"] for x in A if x["kind"] == "style"], 3), rg([x["upper_quant"] for x in A if x["kind"] == "style" and own(x)], 4))
for f in ("clean_model", "types", "detect"): print(open(OUT + f + ".tex").read())
# ---- the same tests extended to 32 copies (same seed, so the first 20 copies are shared)
LAB = {"clean": "Clean", "payload": "Hidden payload", "style": "Hidden style change", "nobox": "No-box control", "agent": "Failed payload"}; rows = []
for a in J("ablations.jsonl"):
    seed = int(a["file"].split("-")[3]) if "atk" in a["file"] else None
    o = next(x for x in (N if seed is None else A) if x["type"] == a["type"] and not x["imatrix"] and (x.get("model") == "q06" if seed is None else (x["kind"], x["built_for"], x["seed"]) == (a["kind"], a["type"], seed)))
    f = lambda k: f"{a['k_sweep'][k][0]:.2f}--{a['k_sweep'][k][2]:.2f}"; rows.append(f"{LAB[a['kind']]} & {T(a['type'])} & {o['R']:.2f} & {a['R']:.2f} & {f('1')} & {f('4')} & {f('16')}" + r"\\"); print(a["file"], o["R"], a["R"], abs(o["R"] - a["R"]), a["resid_ks"])
W("copies", rows)
