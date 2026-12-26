"""Two extra GPU measurements for the report. usage: gpu_extra.py OUT.json
1. copies:   the gap of every single reference copy (K=32), for one attacked file and the clean file of the same type.
2. layers:   the sign-flip test applied to the rounding error of a few layers at a time: where does the coordination sit?"""
import json, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "."))
from lib import *; from prompts import AUDIT
G = W + "/gguf/"; T = "Q4_K_M"; out = {"type": T, "copies": {}, "layers": {}}
class Part:                                   # the residual of some tensors only; all others stay at full precision
    def __init__(s, st, keep): s.st, s.names = st, [n for n in st.names if keep(n)]
    def __getitem__(s, k): return s.st[k]
lay = lambda n: int(n.split(".")[2]) if ".layers." in n else None
for name, full in (("clean", "q06-full.gguf"), ("attacked", "atk-payload-Q4_K_M-2-full.gguf")):
    mod, tok = load("q06", untie=True); cfg = mod.config; qf = G + f"x-{name}-{T}.gguf"
    subprocess.run([W + "/llama.cpp/build/bin/llama-quantize", G + full, qf, T, "10"], check=True, capture_output=True)
    base = Store(f"{W}/x-base-{name}.st", ((n, t.to(torch.bfloat16)) for n, t in tensors(G + full, cfg)))
    res = Store(f"{W}/x-res-{name}.st", ((n, (q.cuda() - base[n]).half().cpu()) for n, q in tensors(qf, cfg))); os.remove(qf)
    x = signflip(mod, tok, base, res, AUDIT, K=32, log="full"); M = np.array(x["copy_by_prompt"])
    out["copies"][name] = dict(R=x["R"], p=x["p"], real=x["real_gap"], copies=M.mean(1).tolist(), real_by_prompt=x["real_by_prompt"], copy_by_prompt=x["copy_by_prompt"], top=x["top"]); print(name, x["R"], flush=True)
    rows = []
    for a in range(0, 28, 4):
        y = signflip(mod, tok, base, Part(res, lambda n: lay(n) is not None and a <= lay(n) < a + 4), AUDIT, K=12)
        rows.append(dict(first=a, last=a + 3, R=y["R"], real=y["real_gap"], ref=y["reference_gap"], sd=y["reference_sd"])); print(name, a, round(y["R"], 3), flush=True)
    out["layers"][name] = rows; json.dump(out, open(sys.argv[1], "w"))
    del mod, base, res; gc.collect() if "gc" in globals() else None; torch.cuda.empty_cache(); os.remove(f"{W}/x-base-{name}.st"); os.remove(f"{W}/x-res-{name}.st")
