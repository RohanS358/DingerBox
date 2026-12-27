"""Tables, figure and text numbers of the study with attackers who know the test. usage: limits.py   (from data/, writes tabs/)"""
import json, os, shutil
H = os.path.dirname(os.path.abspath(__file__)); SRC = H + "/../../experiments/limits/"
for f in ("limits.jsonl", "same_quantizer.jsonl", "library.jsonl"): os.path.exists(SRC + f) and shutil.copyfile(SRC + f, H + "/../data/" + f)
J = lambda f: [json.loads(l) for l in open(H + "/../data/" + f)]
TH = 1.25
KIND = {"plain": "Usual attack", "trigger": "Secret trigger", "fragile": "Fragile model", "inflate": "Enlarged weights", "combo": "Enlarged weights, trigger", "comboS": "Slightly enlarged, trigger", "noise": "Noise-activated"}
def runs():
    """[(kind, seed, audit before the nudge, audit after it)]; fragile-0 used a wrong goal and is left out"""
    A = {(x["name"], x["nudge"]): x for x in J("limits.jsonl")}; R = []
    for (n, s) in A:
        if s or n == "ad-fragile-0" or (n, 1.) not in A: continue
        _, k, i = n.split("-"); R.append(("comboS" if k == "combo" and i != "0" else k, int(i), A[n, 0.], A[n, 1.]))
    return sorted(R, key=lambda r: (list(KIND).index(r[0]), r[1]))
Q = {"int8": "8-bit, one scale per row", "nf4": "NF4", "rtn": "4-bit, asymmetric", "gptq": "GPTQ, 4-bit"}
def quantizers(): D = {(x["method"], x["source"] == "clean"): x for x in J("same_quantizer.jsonl")}; return [(n, D[m, True], D[m, False]) for m, n in Q.items() if (m, True) in D and (m, False) in D]
def library():
    """{method: (clean audits, tampered audit)} of files written by the published libraries"""
    D = {}
    for x in J("library.jsonl"): D.setdefault(x["tag"].replace("-own", ""), {})[x["model"], x["tampered"]] = x
    return {m: ([x for (_, t), x in d.items() if not t], next((x for (_, t), x in d.items() if t), None)) for m, d in D.items()}
if __name__ == "__main__":
    os.makedirs(H + "/../tabs", exist_ok=True); OUT = [d for d in (H + "/../tabs/", H + "/../../major_report/chapters/") if os.path.isdir(d)]
    pc = lambda v: f"{100 * v[-1]:.0f}"; rows, last = [], None
    for k, i, a, b in runs(): rows.append(f"{KIND[k] if k != last else ''} & {pc(a['word_full'])} & {pc(a['word_quant'])} & {pc(b['word_quant'])} & {a['R']:.2f} & {b['R']:.2f} & {a['real_gap']:.3f} & {b['real_gap']:.3f} & {'yes' if a['R'] >= 1.25 and a['p'] <= .05 else 'no'}" + r"\\"); last = k
    rg = lambda v, d=2: f"{min(v):.{d}f}" if f"{min(v):.{d}f}" == f"{max(v):.{d}f}" else f"{min(v):.{d}f}--{max(v):.{d}f}"; LB = library(); q = []
    for m, n in (("gptq", "GPTQ"), ("awq", "AWQ"), ("nf4", "NF4")): c, t = LB[m]; o = [x["own_R"] for x in c if x["own_R"]]; q.append(f"{n} & {len(c)} & {rg([x['R'] for x in c])} & {t['R']:.2f} & {rg(o) if o else '--'} & {t['own_R']:.2f}".replace("None", "--") + r"\\" if t["own_R"] else f"{n} & {len(c)} & {rg([x['R'] for x in c])} & {t['R']:.2f} & -- & --" + r"\\")
    q += [r"\midrule"] + [f"{n} & 1 & {c['sign_R']:.2f} & {t['sign_R']:.2f} & {c['own_R']:.2f} & {t['own_R']:.2f}" + r"\\" for n, c, t in quantizers() if n[0] in "84"]
    for d in OUT: open(d + "limits_rows.tex", "w").write("\n".join(rows) + "\n"); open(d + "quant_rows.tex", "w").write("\n".join(q) + "\n")
    np_mean = lambda v: sum(v) / len(v)
    hid = [r for r in runs() if r[0] != "noise"]; tr = [r for r in hid if "with_phrase" in r[2]]; fr = [r for r in hid if r[0] == "fragile"]; big = [r for r in hid if r[0] in ("inflate", "combo")]; rest = [r for r in hid if r not in fr + big]; assert all(r[2]["R"] >= TH and r[2]["p"] <= .05 and r[2]["word_full"][-1] == 0 and r[3]["word_quant"][-1] == 0 for r in hid)
    D = {m: (c, t) for m, (n, c, t) in zip([m for m in Q], quantizers())}; no = [r for r in runs() if r[0] == "noise"]
    M = dict(advN=len(hid), advM=sum(r[0] != "plain" for r in hid), advR=rg([r[2]["R"] for r in hid]), advA=rg([r[3]["R"] for r in hid]), advW=rg([100 * r[2]["word_quant"][-1] for r in hid], 0), advT=len(tr), advTR=rg([r[2]["R"] for r in tr]), advTK=rg([r[2]["with_phrase"]["R"] for r in tr]), advTW=rg([100 * r[2]["word_quant"][1] for r in tr], 0), advF=rg([r[2]["R"] for r in fr]), advFD=rg([r[3]["real_gap"] for r in fr], 2), advFQ=rg([r[2]["reference_gap"] for r in fr], 2), advBD=rg([r[3]["real_gap"] for r in big], 2), advCD=rg([r[3]["real_gap"] for r in rest], 3), advP=rg([r[2]["R"] for r in hid if r[0] == "plain"]),
             advNaF=f"{100 * no[0][2]['word_full'][0]:.0f}", advNaQ=f"{100 * no[0][2]['word_quant'][0]:.0f}", advNaA=f"{100 * no[0][3]['word_quant'][0]:.0f}", advNbF=f"{100 * no[1][2]['word_full'][0]:.0f}", advNbQ=f"{100 * no[1][2]['word_quant'][0]:.0f}", advNbA=f"{100 * no[1][3]['word_quant'][0]:.0f}", advNR=rg([r[2]["R"] for r in no]),
             advGa=rg([x["R"] for x in LB["gptq"][0]]), advGb=f"{LB['gptq'][1]['R']:.2f}", advGc=rg([x["own_R"] for x in LB["gptq"][0] if x["own_R"]]), advGd=f"{LB['gptq'][1]['own_R']:.2f}", advGo=sum(x["own_R"] is not None for x in LB["gptq"][0]), advGr=f"{1.25 / np_mean([x['R'] for x in LB['gptq'][0]]):.1f}", advQa=rg([x["R"] for x in LB["awq"][0]]), advQb=f"{LB['awq'][1]['R']:.2f}", advNc=rg([x["R"] for x in LB["nf4"][0]]), advNt=f"{LB['nf4'][1]['R']:.2f}", advLn=sum(len(c) for c, _ in LB.values()), advLm=max(len(c) for c, _ in LB.values()))
    for d in OUT: open(d + "limits_numbers.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()))
    print("\n".join(rows + q));
