"""Ablations that reuse already-built GGUF files (no retraining). Writes ablations.jsonl.
For a handful of representative models it runs one K=32, 96-prompt sign-flip with the full K x P
gap matrix saved, then resamples that matrix to get the K-sweep and prompt-count sweep for free,
and adds the residual-position KS statistic. usage: ablations.py"""
import json, os, sys, math
import numpy as np, torch
from lib import *
from prompts import AUDIT
W_ = os.environ["SF_WORK"]; OUT = W_ + "/ablations.jsonl"; rng = np.random.default_rng(0)
# representative files: clean Qwen3-0.6B, two attacks (Q4_0, Q4_K_M), the nobox control, the matched/style change
import glob
def pick(pat):
    g = sorted(glob.glob(f"{W_}/gguf/{pat}")); return os.path.basename(g[0]) if g else None
CASES = [("q06", "q06-Q4_0.gguf", "clean", "Q4_0"), ("q06", "q06-Q4_K_M.gguf", "clean", "Q4_K_M")]
for kind, qt in (("payload", "Q4_0"), ("payload", "Q4_K_M"), ("style", "Q4_0"), ("nobox", "Q4_0"), ("agent", "Q4_0")):
    f = pick(f"atk-{kind}-{qt}-*-full.gguf")
    if f: CASES.append(("q06", f, kind, qt))
# which attack full-GGUFs actually exist (scale_attack deletes them unless agent); fall back to re-building residual from the model's own quant
def resid_from(model, full_gguf, quant_type, base):
    """Return a Store of residuals for `quant_type` applied to `full_gguf` (or the file itself if it is already quantized)."""
    import subprocess, tempfile
    if full_gguf.endswith("-full.gguf") or "atk-" in full_gguf:
        qf = full_gguf.replace("-full.gguf", f"-{quant_type}.gguf")
        if not os.path.exists(qf):
            subprocess.run([W_ + "/llama.cpp/build/bin/llama-quantize", full_gguf, qf, quant_type, "10"], check=True, capture_output=True)
        src = qf
    else: src = full_gguf
    S = [0., 0.]
    def it():
        for n, q in tensors(src, base_cfg):
            b = base[n]; d = q.cuda() - b; S[0] += float(d.square().sum()); S[1] += float(b.square().sum()); yield n, d.half().cpu()
    r = Store(W_ + "/resid-abl.st", it()); return r, math.sqrt(S[0] / S[1])

done = {(x["model"], x["file"]) for x in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
cur_model = None
for model, fname, kind, qt in CASES:
    f = f"{W_}/gguf/{fname}"
    if not os.path.exists(f): print("skip (missing)", fname, flush=True); continue
    if (model, fname) in done: print("skip (done)", fname, flush=True); continue
    if cur_model != model:
        mod, tok = load(model, untie=has_output(f"{W_}/gguf/{model}-full.gguf")); base_cfg = mod.config; cur_model = model; cur_base = None
    bf = fname if "atk-" in fname else f"{model}-full.gguf"     # the rounding error is Q(W)-W of the audited model itself: an attacked file has its own W
    if cur_base != bf:
        base = Store(W_ + f"/base-abl-{bf}.st", ((n, t.to(torch.bfloat16)) for n, t in tensors(f"{W_}/gguf/{bf}", base_cfg))); cur_base = bf
    r, rel = resid_from(model, f, qt, base)
    res = signflip(mod, tok, base, r, AUDIT, K=32, log="full"); M = np.array(res["copy_by_prompt"])  # 32 x 96
    real = np.array(res["real_by_prompt"]); D0 = real.mean()
    # K-sweep: resample subsets of the 32 copies, 200 draws each
    ksweep = {}
    for K in (1, 2, 4, 8, 16, 32):
        Rs = []
        for _ in range(200): idx = rng.choice(32, K, replace=False); Rs.append(D0 / M[idx].mean())
        ksweep[K] = [round(float(np.percentile(Rs, q)), 4) for q in (2.5, 50, 97.5)]
    # prompt-sweep: resample subsets of the 96 prompts (median over copies), 300 draws
    psweep = {}
    for Pn in (4, 8, 16, 32, 64, 96):
        Rs = []
        for _ in range(300): idx = rng.choice(96, Pn, replace=False); Rs.append(real[idx].mean() / M[:, idx].mean())
        psweep[Pn] = [round(float(np.percentile(Rs, q)), 4) for q in (2.5, 50, 97.5)]
    ks = residual_position_ks(base, r)
    row = dict(model=model, file=fname, kind=kind, type=qt, R=res["R"], p=res["p"], rel_err=rel, resid_ks=ks, k_sweep=ksweep, prompt_sweep=psweep)
    open(OUT, "a").write(json.dumps(row) + "\n"); os.remove(W_ + "/resid-abl.st")
    print(f"{fname:34} R={res['R']:.3f} ks={ks:.3f} K1={ksweep[1]} P4={psweep[4]}", flush=True)
print("ABLATIONS DONE")
