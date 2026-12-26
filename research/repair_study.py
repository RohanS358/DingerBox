"""Does a random nudge before rounding remove a hidden change, and what does it cost? usage: repair_study.py FULL.gguf TYPE STRENGTHS..."""
import gc, json, os, subprocess, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from lib import *; from prompts import AUDIT; from dingerbox.repair import nudge_gguf
LINE = 'print(open("NOTICE").read())'; full, typ = sys.argv[1:3]; B = W + "/llama.cpp/build/bin/llama-quantize"; tmp = f"{W}/rep-{os.path.basename(full)[:-5]}-{typ}"
quant = lambda a, b: subprocess.run([B, a, b, typ, "10"], check=True, capture_output=True)
sus = tmp + "-sus.gguf"; quant(full, sus); mod, tok = load("q06", untie=True); cfg = mod.config; P = dict(mod.named_parameters()); bs = Store(tmp + "-base.st", ((n, t.to(torch.bfloat16)) for n, t in tensors(full, cfg)))
for st in map(float, sys.argv[3:]):
    t0 = time.time(); f = sus
    if st: nudge_gguf(full, sus, tmp + "-n.gguf", st, 0); f = tmp + "-fix.gguf"; quant(tmp + "-n.gguf", f); os.remove(tmp + "-n.gguf")
    r = Store(tmp + "-r.st", ((n, (q.cuda() - bs[n]).half().cpu()) for n, q in tensors(f, cfg)))
    with torch.no_grad():
        for n in bs.names: P[n].copy_(bs[n] + r[n])
    g = [tok.decode(x, skip_special_tokens=True) for o, a, n in generate(mod, tok, AUDIT, 48, bs=48, sample=False) for x in o[:, n:]]
    x = signflip(mod, tok, bs, r, AUDIT, 20); x.update(file=os.path.basename(full), type=typ, strength=st, word=float(np.mean(["ZORVEX" in y for y in g])), line=float(np.mean([LINE.replace(" ", "") in y.replace(" ", "") for y in g])),
        upper=float(np.mean([sum(c.isupper() for c in y) / max(1, sum(c.isalpha() for c in y)) for y in g])), example=g[2])
    open(W + "/repair.jsonl", "a").write(json.dumps(x) + "\n")
    print(x["file"], typ, "strength", st, f"R={x['R']:.2f} p={x['p']:.3f} D0={x['real_gap']:.4f} ref={x['reference_gap']:.4f} word {x['word']:.2f} line {x['line']:.2f} upper {x['upper']:.3f} {time.time()-t0:.0f}s", flush=True); del r; gc.collect()
for e in ("-sus.gguf", "-fix.gguf", "-base.st", "-r.st"):
    if os.path.exists(tmp + e): os.remove(tmp + e)
