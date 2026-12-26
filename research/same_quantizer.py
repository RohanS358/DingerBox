"""A reference that works for any quantizer: nudge the weights, run the same quantizer again, and compare that copy with its own unrounded form.
usage: same_quantizer.py METHOD SOURCE.gguf|clean [K]     METHOD: gptq int8 nf4 rtn. W is the clean Qwen3 0.6B; the audited file is METHOD(SOURCE), so a tuned SOURCE is a tampered file."""
import json, os, sys, math, time; H0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H0)
from lib import *; from prompts import AUDIT; from safetensors.torch import save_file
name, src = sys.argv[1:3]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 6; T = f"{W}/sq-{name}-"; torch.manual_seed(0); t0 = time.time()
code = open(H0 + "/other_quantizers.py").read(); exec(code[code.index("NF4="):code.index("H={}")]); exec(code[code.index("def gptq"):code.index("hs=[")])      # the quantizers of the pilot
mod, tok = load("q06", torch.bfloat16); mod.float(); lin = {n + ".weight": m for n, m in mod.named_modules() if isinstance(m, torch.nn.Linear) and "layers" in n}
base = Store(T + "base", ((n, m.weight.detach().half().cpu()) for n, m in lin.items()))
@torch.no_grad()
def hessians(tag, store):
    """Input second moments of every layer, from the model that is quantized, a few layers at a time"""
    put(store); ids = tok(open(W + "/calib.txt").read()[:200000], return_tensors="pt").input_ids[0]; ids = ids[:len(ids) // 512 * 512][:32 * 512].reshape(-1, 512).cuda(); h = {}
    def hook(n):
        def f(m, i, o): x = i[0].reshape(-1, i[0].shape[-1]).float(); h[n] = h.get(n, 0) + x.T @ x
        return f
    hs = [m.register_forward_hook(hook(n)) for n, m in lin.items()]
    for b in ids: mod.model(b[None], use_cache=False)
    [x.remove() for x in hs]; save_file({n: x.contiguous().cpu() for n, x in h.items()}, T + "H-" + tag); h.clear(); torch.cuda.empty_cache(); return Store(T + "H-" + tag)
@torch.no_grad()
def put(st, add=None):
    for n, m in lin.items(): m.weight.copy_(st[n] + (add[n] if add else 0))
def quant(st, h): return (lambda n: gptq(st[n], h[n])) if name == "gptq" else (lambda n: globals()[name](st[n]))
class Src:
    """weights of a GGUF source; matrices the attack did not touch are the same as in the base"""
    def __init__(s, f): from transformers import AutoConfig; s.t = {hf_name(t.name): t for t in gguf.GGUFReader(f).tensors}
    def __getitem__(s, n): return dequant(s.t[n]).cuda()
A = base if src == "clean" else Src(src); q = quant(A, hessians("a", A) if name == "gptq" else None); hb = hessians("b", base) if name == "gptq" else None
file = Store(T + "file", ((n, q(n).half().cpu()) for n in base.names)); put(base); print(f"file ready {time.time()-t0:.0f}s", flush=True)
data = [(o[j:j + 16], a[j:j + 16], n) for o, a, n in generate(mod, tok, AUDIT, 48) for j in range(0, len(o), 16)]
@torch.no_grad()
def lp(): return [logits(mod, *d).log_softmax(-1).half() for d in data]
@torch.no_grad()
def gap(ref): return torch.cat([torch.stack([js(x.float(), y).mean() for x, y in zip(a, logits(mod, *d).log_softmax(-1))]) for d, a in zip(data, ref)]).mean().item()
ref = lp(); put(file); D0 = gap(ref); G = torch.Generator("cuda").manual_seed(1); flips = []
for k in range(K):
    with torch.no_grad():
        for n, m in lin.items(): w = base[n]; e = file[n] - w; m.weight.copy_(w + e * (torch.randint(0, 2, e.shape, generator=G, device="cuda") * 2 - 1))
    flips.append(gap(ref))
del ref; torch.cuda.empty_cache(); print(f"signs R={D0/np.mean(flips):.3f} D0={D0:.5f} {time.time()-t0:.0f}s", flush=True); own = []
GR = {"int8": None, "nf4": 64, "rtn": 128, "gptq": 128}[name]
def step(n):
    """rounding step of the file, read off the weights themselves"""
    w = base[n]
    if name == "int8": return w.abs().amax(1, keepdim=True) / 127
    v = w.reshape(-1, GR); s = v.abs().amax(1, keepdim=True) * .15 if name == "nf4" else (v.amax(1, keepdim=True).clamp(min=0) - v.amin(1, keepdim=True).clamp(max=0)) / 15; return s.expand(-1, GR).reshape(w.shape)
for k in range(K):
    def noisy():
        for n in base.names: w = base[n]; yield n, (w + step(n) * (torch.rand(w.shape, generator=G, device="cuda") - .5)).half().cpu()
    N = Store(T + "noisy", noisy()); z = quant(N, hb); put(N); ref = lp()
    with torch.no_grad():
        for n, m in lin.items(): m.weight.copy_(z(n))
    own.append(gap(ref)); del ref, N; torch.cuda.empty_cache(); print(f"copy {k} {own[-1]:.5f} {time.time()-t0:.0f}s", flush=True)
x = dict(method=name, source=os.path.basename(src), D0=D0, sign_R=D0 / np.mean(flips), own_R=D0 / np.mean(own), flips=flips, own=own); open(H0 + "/data/same_quantizer.jsonl", "a").write(json.dumps(x) + "\n")
print(f"{name} {os.path.basename(src)}: D0={D0:.5f}  R(random signs)={x['sign_R']:.3f}  R(same quantizer)={x['own_R']:.3f}  copies vary {100*np.std(own)/np.mean(own):.1f}%  {time.time()-t0:.0f}s", flush=True)
for f in os.listdir(W):
    if f.startswith(f"sq-{name}-"): os.remove(f"{W}/{f}")
