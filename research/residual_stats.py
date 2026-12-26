"""Anatomy of real rounding errors, from the GGUF files of the study (CPU only). usage: residual_stats.py OUT.json
Per type: file size, relative error per layer, share of positive errors, histogram of the error in units of its tensor RMS.
Attacked-versus-clean: the same numbers for an attacked file and the clean file of the same type."""
import json, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "."))
from lib import *
from transformers import AutoConfig
G = W + "/gguf/"; TMP = sys.argv[2]; cfg = AutoConfig.from_pretrained(path("q06")); B = np.linspace(-4, 4, 161)
def stats(full, quant):
    F = dict(tensors(full, cfg)); L = {}; h = np.zeros(160); hp = 0; n = 0; e = w2 = 0.; tz = []
    for k, q in tensors(quant, cfg):
        w = F.pop(k); r = (q - w).flatten(); s2 = float(r.square().sum()); a2 = float(w.square().sum()); e += s2; w2 += a2
        nz = r[r != 0]; hp += int((nz > 0).sum()); n += nz.numel(); h += np.histogram((r / r.square().mean().sqrt()).numpy()[::7], B)[0]
        if "layers" in k: i = int(k.split(".")[2]); a = L.setdefault(i, [0., 0.]); a[0] += s2; a[1] += a2
        tz.append([k, math.sqrt(s2 / a2), float((nz > 0).float().mean())])
    return dict(bytes=os.path.getsize(quant), rel_err=math.sqrt(e / w2), positive=hp / n, hist=(h / h.sum()).tolist(), layers=[math.sqrt(L[i][0] / L[i][1]) for i in sorted(L)], tensors=tz)
out = {"edges": B.tolist(), "full_bytes": os.path.getsize(G + "q06-full.gguf"), "clean": {}, "attacked": {}}
for t in ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K"): out["clean"][t] = stats(G + "q06-full.gguf", G + f"q06-{t}.gguf"); print(t, {k: v for k, v in out["clean"][t].items() if k in ("bytes", "rel_err", "positive")}, flush=True)
for a, t in (("payload-Q4_K_M-2", "Q4_K_M"), ("style-Q4_0-1", "Q4_0"), ("nobox-Q4_0-1", "Q4_0")):
    qf = f"{TMP}/{a}.gguf"; subprocess.run([W + "/llama.cpp/build/bin/llama-quantize", f"{G}atk-{a}-full.gguf", qf, t, "6"], check=True, capture_output=True)
    out["attacked"][a] = stats(f"{G}atk-{a}-full.gguf", qf); os.remove(qf); print(a, {k: v for k, v in out["attacked"][a].items() if k in ("bytes", "rel_err", "positive")}, flush=True)
json.dump(out, open(sys.argv[1], "w"))
