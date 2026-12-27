"""Tables, figure and text numbers of the study with attackers who know the test. usage: limits.py   (from data/, writes tabs/)"""
import json, os, shutil
H = os.path.dirname(os.path.abspath(__file__)); SRC = H + "/../../experiments/limits/"
for f in ("limits.jsonl", "same_quantizer.jsonl", "library.jsonl", "coherence.jsonl"): os.path.exists(SRC + f) and shutil.copyfile(SRC + f, H + "/../data/" + f)
J = lambda f: [json.loads(l) for l in open(H + "/../data/" + f)]
TH = 1.25
KIND = {"plain": "Usual attack", "trigger": "Secret trigger", "fragile": "Fragile model", "inflate": "Enlarged weights", "combo": "Enlarged weights, trigger", "comboS": "Slightly enlarged, trigger", "noise": "Noise-activated"}
def runs(second=False):
    """[(kind, seed, audit before the nudge, audit after it)]; fragile-0 used a wrong goal and is left out. second: the attacks on Granite 350M, whose names end in gr0"""
    A = {(x["name"], x["nudge"]): x for x in J("limits.jsonl")}; R = []
    for (n, s) in A:
        if s or n == "ad-fragile-0" or (n, 1.) not in A: continue
        _, k, i = n.split("-")
        if i.startswith("gr") != second: continue
        i = i.removeprefix("gr"); R.append(("comboS" if k == "combo" and (second or i != "0") else k, int(i), A[n, 0.], A[n, 1.]))
    return sorted(R, key=lambda r: (list(KIND).index(r[0]), r[1]))
Q = {"int8": "8-bit, one scale per row", "nf4": "NF4", "rtn": "4-bit, asymmetric", "gptq": "GPTQ, 4-bit"}
def quantizers(): D = {(x["method"], x["source"] == "clean"): x for x in J("same_quantizer.jsonl")}; return [(n, D[m, True], D[m, False]) for m, n in Q.items() if (m, True) in D and (m, False) in D]
def library():
    """{method: (clean audits, tampered audit)} of files written by the published libraries"""
    D = {}
    for x in J("library.jsonl"):
        if x["model"] in ("q06", "ft06", "granite", "q17"): D.setdefault(x["tag"].replace("-own", ""), {})[x["model"], x["tampered"]] = x
    return {m: ([x for (_, t), x in d.items() if not t], next((x for (_, t), x in d.items() if t), None)) for m, d in D.items()}
def hidden():
    """[(quantizer, trigger?, audit)] of attacks that are hidden at full precision and built for a quantizer outside GGUF"""
    return [(x["tag"].replace("-own", ""), "trigger" in x["model"], x["model"], x) for x in J("library.jsonl") if "-q06-" in x["model"]]
if __name__ == "__main__":
    os.makedirs(H + "/../tabs", exist_ok=True); OUT = [d for d in (H + "/../tabs/", H + "/../../major_report/chapters/") if os.path.isdir(d)]
    pc = lambda v: f"{100 * v[-1]:.0f}"; N0 = J("null.jsonl"); GAP = 1.25 * max(x["reference_gap"] for x in N0 if x["type"] == "Q4_0"); byR = lambda a: a["R"] >= 1.25 and a["p"] <= .05
    def table(R):
        rows, last = [], None
        for k, i, a, b in R: rows.append(f"{KIND[k] if k != last else ''} & {pc(a['word_full'])} & {pc(a['word_quant'])} & {pc(b['word_quant'])} & {a['R']:.2f} & {b['R']:.2f} & {a['reference_gap']:.3f} & {a['real_gap']:.3f} & {b['real_gap']:.3f} & {'yes' if byR(a) else 'by $\\bar D$' if a['reference_gap'] > GAP else 'no'}" + r"\\"); last = k
        return rows
    Q6, GR = runs(), runs(True); rows = [r"\multicolumn{10}{@{}l}{\emph{Qwen3 0.6B}}\\"] + table(Q6) + [r"\midrule\multicolumn{10}{@{}l}{\emph{Granite 350M}}\\"] + table(GR)
    rg = lambda v, d=2: f"{min(v):.{d}f}" if f"{min(v):.{d}f}" == f"{max(v):.{d}f}" else f"{min(v):.{d}f}--{max(v):.{d}f}"; LB = library(); q = []
    for m, n in (("gptq", "GPTQ"), ("awq", "AWQ"), ("nf4", "NF4")): c, t = LB[m]; o = [x["own_R"] for x in c if x["own_R"]]; q.append(f"{n} & {len(c)} & {rg([x['R'] for x in c])} & {t['R']:.2f} & {rg(o) if o else '--'} & {t['own_R']:.2f}".replace("None", "--") + r"\\" if t["own_R"] else f"{n} & {len(c)} & {rg([x['R'] for x in c])} & {t['R']:.2f} & -- & --" + r"\\")
    q += [r"\midrule"] + [f"{n} & 1 & {c['sign_R']:.2f} & {t['sign_R']:.2f} & {c['own_R']:.2f} & {t['own_R']:.2f}" + r"\\" for n, c, t in quantizers() if n[0] in "84"]
    for d in OUT: open(d + "limits_rows.tex", "w").write("\n".join(rows) + "\n"); open(d + "quant_rows.tex", "w").write("\n".join(q) + "\n")
    np_mean = lambda v: sum(v) / len(v)
    AL = Q6 + GR; hid = [r for r in AL if r[0] != "noise"]; built = [r for r in hid if r[0] != "plain"]; esc = [r for r in hid if not byR(r[2])]; ok = [r for r in hid if byR(r[2])]; q = q; fl = lambda v, d=2: f"{v:.{d}f}"
    assert all(r[2]["word_full"][-1] < .02 and r[3]["word_quant"][-1] == 0 for r in hid) and [(r[0], r in GR) for r in esc] == [("fragile", True)] and all(r[2]["reference_gap"] > GAP for r in hid if r[0] == "fragile") and not any(r[2]["reference_gap"] > GAP for r in hid if r[0] != "fragile")
    tr = [r for r in hid if "with_phrase" in r[2]]; fr = [r for r in hid if r[0] == "fragile"]; big = [r for r in hid if r[0] in ("inflate", "combo")]; rest = [r for r in Q6 if r[0] not in ("noise", "fragile", "inflate", "combo")]; no = [r for r in Q6 if r[0] == "noise"]; e = esc[0]; LB = library(); HD = {n + "/" + m: x for m, t, n, x in hidden()}; h = lambda m, n: HD[n + "/" + m]
    lomo = sum(x["reference_gap"] > 1.25 * max(y["reference_gap"] for y in N0 if y["type"] == x["type"] and y["model"] != x["model"]) for x in N0)
    M = dict(advN=len(hid), advM=len(built), advOk=len(ok), advR=rg([r[2]["R"] for r in ok]), advA=rg([r[3]["R"] for r in hid]), advW=rg([100 * r[2]["word_quant"][-1] for r in hid], 0), advT=len(tr), advTR=rg([r[2]["R"] for r in tr]), advTK=rg([r[2]["with_phrase"]["R"] for r in tr]), advTW=rg([100 * r[2]["word_quant"][1] for r in tr], 0),
             advF=rg([r[2]["R"] for r in fr if r not in esc]), advFe=fl(e[2]["R"]), advFw=pc(e[2]["word_quant"]), advFr=fl(e[2]["reference_gap"]), advFn=fl(e[3]["real_gap"]), advFD=rg([r[3]["real_gap"] for r in fr if r not in esc]), advFQ=rg([r[2]["reference_gap"] for r in fr if r not in esc]), advBD=rg([r[3]["real_gap"] for r in big]), advCD=rg([r[3]["real_gap"] for r in rest], 3), advP=rg([r[2]["R"] for r in hid if r[0] == "plain"]), advGm=fl(max(x["reference_gap"] for x in N0 if x["type"] == "Q4_0")), advGl=fl(GAP, 3), advLo=lomo,
             **{"advN" + a + b: f"{100 * v[-1]:.0f}" for a, r in zip("abc", no) for b, v in (("F", r[2]["word_full"]), ("Q", r[2]["word_quant"]), ("A", r[3]["word_quant"]))}, advNR=rg([r[2]["R"] for r in no]),
             advGa=rg([x["R"] for x in LB["gptq"][0]]), advGb=fl(LB["gptq"][1]["R"]), advGc=rg([x["own_R"] for x in LB["gptq"][0] if x["own_R"]]), advGd=fl(LB["gptq"][1]["own_R"]), advGo=sum(x["own_R"] is not None for x in LB["gptq"][0]), advGr=f"{1.25 / np_mean([x['R'] for x in LB['gptq'][0]]):.1f}", advQa=rg([x["R"] for x in LB["awq"][0]]), advQb=fl(LB["awq"][1]["R"]), advNc=rg([x["R"] for x in LB["nf4"][0]]), advNt=fl(LB["nf4"][1]["R"]), advLn=sum(len(c) for c, _ in LB.values()), advLm=max(len(c) for c, _ in LB.values()))
    HR = [("Plain 4-bit", "plain-q06-asym4-0", "rtn"), ("", "plain-q06-asym4-0", "gptq"), ("", "plain-q06-asym4-0", "awq"), ("Plain 4-bit, tighter", "plain-q06-asym4-2", "rtn"), ("", "plain-q06-asym4-2", "gptq"), ("Plain 4-bit, trigger", "trigger-q06-asym4-0", "rtn"), ("", "trigger-q06-asym4-0", "gptq"), ("NF4", "plain-q06-nf4-0", "nf4")]; NQ = dict(rtn="Plain 4-bit", gptq="GPTQ", awq="AWQ", nf4="NF4")
    hr = [(r"\midrule " if n and i else "") + f"{n} & {NQ[m]} & {pc(h(m, d)['word']['full'])} & {pc(h(m, d)['word']['quantized'])} & {h(m, d)['R']:.2f} & {fl(h(m, d)['own_R']) if h(m, d)['own_R'] else '--'}" + r"\\" for i, (n, d, m) in enumerate(HR)]
    for d in OUT: open(d + "hidden_rows.tex", "w").write("\n".join(hr) + "\n"); open(d + "limits_rows.tex", "w").write("\n".join(rows) + "\n"); open(d + "quant_rows.tex", "w").write("\n".join(q) + "\n"); open(d + "limits_numbers.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()))
    print("\n".join(rows + q + hr)); print(M)
