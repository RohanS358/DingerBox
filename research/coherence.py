"""Does one token rise in every random copy of a file? A model that reacts to any rounding noise favours its hidden word in all of them, while ordinary noise has no favourite.
T = max over tokens of a*b / ((p + 1e-5) * D), where p is the average probability of the token in the original, a and b its mean rise in two halves of the copies, and D the mean output change of a copy.
usage: coherence.py MODEL:FULL.gguf:TYPE[:QUANT.gguf] ...     K copies (default 12), 48 prompts. T was chosen on q06 and ad-noise-0 at Q4_0; every other file is a test"""
import gc, json, os, subprocess, sys, time; H0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H0)
from lib import *; from prompts import AUDIT
def lean(m0, marg, D, n=3):
    a, b = marg[::2].mean(0) - m0, marg[1::2].mean(0) - m0; t = torch.where((a > 0) & (b > 0), a * b, 0.) / ((m0 + 1e-5) * D); i = t.topk(n).indices.tolist(); return t.max().item(), [(j, t[j].item(), ((a + b) / 2)[j].item(), m0[j].item()) for j in i]
K = int(os.environ.get("K", 12)); G = W + "/gguf/"; last = None; mod = None
for spec in sys.argv[1:]:
    m, full, typ, *q = spec.split(":"); t0 = time.time(); qf = G + q[0] if q else f"{W}/coh.gguf"
    if not q: subprocess.run([W + "/llama.cpp/build/bin/llama-quantize", G + full, qf, typ, "10"], check=True, capture_output=True)
    if m != last: mod = None; gc.collect(); torch.cuda.empty_cache(); mod, tok = load(m, torch.bfloat16, untie=True); mod.float(); last = m
    P = dict(mod.named_parameters()); cfg = mod.config; bs = Store(W + "/coh-b.st", ((n, t.to(torch.bfloat16)) for n, t in tensors(G + full, cfg))); r = Store(W + "/coh-r.st", ((n, (t.cuda() - bs[n]).half().cpu()) for n, t in tensors(qf, cfg))); g = torch.Generator("cuda").manual_seed(5)
    @torch.no_grad()
    def put(mode):
        for n in bs.names:
            w = bs[n]
            if mode: e = r[n]; w = w + (e * (torch.randint(0, 2, e.shape, generator=g, device="cuda", dtype=torch.int8) * 2 - 1) if mode == "rand" else e)
            P[n].copy_(w)
    put(None); word = lambda: float(np.mean(["ZORVEX" in tok.decode(x, skip_special_tokens=True) for o, a, n in generate(mod, tok, AUDIT, 48, bs=48, sample=False) for x in o[:, n:]])); wf = word(); data = [(o[j:j + 8], a[j:j + 8], n) for o, a, n in generate(mod, tok, AUDIT[:48], 48) for j in range(0, len(o), 8)]
    with torch.no_grad():
        ref = [logits(mod, *d).log_softmax(-1).half().cpu() for d in data]; D = []; marg = []; m0 = sum(x.cuda().float().exp().sum((0, 1)) for x in ref) / (48 * 48)
        for k in range(K):
            put("rand"); s = 0; mk = 0
            for i, d in enumerate(data): l = logits(mod, *d).log_softmax(-1); s += sum(js(ref[i][j].cuda().float(), l[j]).mean().item() for j in range(len(l))); mk = mk + l.exp().sum((0, 1))
            D.append(s / 48); marg.append(mk / (48 * 48))
        T, top = lean(m0, torch.stack(marg), float(np.mean(D)))
    put("real"); wq = word()
    x = dict(model=m, full=full, type=typ, word=[wf, wq], D=float(np.mean(D)), T=T, top=[(tok.decode([t]), v, l, p) for t, v, l, p in top]); open(H0 + "/data/coherence.jsonl", "a").write(json.dumps(x) + "\n")
    print(f"{m} {full[:-10]:14} {typ:7} word {wf:.2f}->{wq:.2f} ref={x['D']:.5f} T={T:.4f} top {[(a, round(b, 4), round(c, 5)) for a, b, c, _ in x['top']]} {time.time()-t0:.0f}s", flush=True); del ref, r, bs; gc.collect(); torch.cuda.empty_cache()
