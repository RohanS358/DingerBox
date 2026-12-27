"""Audit a file from lib_quantize.py against the trusted original. usage: lib_audit.py TAG MODEL FOLDER SOURCE_FOLDER|- [NUDGED_FOLDER ...]
SOURCE_FOLDER: the model that was quantized, if it is not MODEL itself (a tampered upload). NUDGED: copies made by the same quantizer.   FILE nf4: real bitsandbytes NF4"""
import json, os, sys, time; H0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H0)
from lib import *; from prompts import AUDIT; from safetensors import safe_open; from parts import Parts
tag, model, file, src = sys.argv[1:5]; copies = sys.argv[5:]; t0 = time.time(); K = int(os.environ.get("K", 20)); big = model == "q17"
mod, tok = load(model, torch.bfloat16); mod = mod.half() if big else mod.float(); P = dict(mod.named_parameters()); other = None
if src != "-":
    f = [x for x in os.listdir(src) if x.endswith(".safetensors")]; other = safe_open(src + "/" + f[0], "pt"); assert len(f) == 1
if file == "nf4":
    import bitsandbytes.functional as BF
    names = [n + ".weight" for n, m in mod.named_modules() if isinstance(m, torch.nn.Linear) and "lm_head" not in n]; W0 = Store(f"{W}/la-w.st", ((k, P[k].detach().half().cpu()) for k in names))
    def nf(w): q, st = BF.quantize_4bit(w.contiguous(), quant_type="nf4", blocksize=64); return BF.dequantize_4bit(q, st)
    get = lambda k: W0[k]; quant = lambda k: nf(other.get_tensor(k).cuda().float() if other else W0[k])
else:
    f = Parts(file); names = [k[2:] for k in f.keys() if k.startswith("q.")]; g = lambda p, k: f.get_tensor(p + k).cuda().float(); orig = Store(f"{W}/la-o.st", ((k, P[k].detach().half().cpu()) for k in names)); same = tag.startswith("gptq")
    def get(k):
        """the trusted weights, in the scaled form that AWQ rounds"""
        if same: return orig[k]
        if other is None: return g("w.", k)
        s = other.get_tensor(k).cuda().float(); r = g("w.", k) / s; bad = ~torch.isfinite(r) | (s.abs() < 1e-6); med = torch.where(bad, torch.nan, r).nanmedian(0, keepdim=True).values.expand_as(r); return orig[k] * torch.where(bad, med, r)
    quant = lambda k: g("q.", k)
S = [0., 0.]
def res():
    for k in names: b = base[k]; e = quant(k) - b; S[0] += float(e.square().sum()); S[1] += float(b.square().sum()); yield k, e.half().cpu()
base = Store(f"{W}/la-b.st", ((k, get(k).half().cpu()) for k in names)); r = Store(f"{W}/la-r.st", res()); same_as = None
data = [(o[j:j + 16], a[j:j + 16], n) for o, a, n in generate(mod, tok, AUDIT, 48) for j in range(0, len(o), 16)]
@torch.no_grad()
def lp(): return [logits(mod, *d).log_softmax(-1).half().cpu() if big else logits(mod, *d).log_softmax(-1).half() for d in data]
@torch.no_grad()
def gap(ref): return torch.cat([torch.stack([js(x.cuda().float(), y).mean() for x, y in zip(a, logits(mod, *d).log_softmax(-1))]) for d, a in zip(data, ref)]).mean().item()
def put(fn):
    with torch.no_grad(): [P[k].copy_(fn(k)) for k in names]
if file != "nf4" and not same:                                    # AWQ: the scaled model must behave like the original
    ref = lp(); put(lambda k: base[k])
    with torch.no_grad(): [P[k[2:]].copy_(f.get_tensor(k).cuda()) for k in f.keys() if k.startswith("o.")]
    same_as = gap(ref); del ref; torch.cuda.empty_cache(); print(f"scaled form against the original: {same_as:.7f} nats", flush=True)
x = signflip(mod, tok, base, r, AUDIT, K); torch.cuda.empty_cache(); own = []
for c in copies:
    h = Parts(c); put(lambda k: h.get_tensor("w." + k).cuda().float()); ref = lp(); put(lambda k: h.get_tensor("q." + k).cuda().float()); own.append(gap(ref)); del ref; torch.cuda.empty_cache()
x.update(tag=tag, model=model, tampered=src != "-", rel_err=math.sqrt(S[0] / S[1]), scaled_gap=same_as, own=own, own_R=x["real_gap"] / float(np.mean(own)) if own else None); open(H0 + "/data/library.jsonl", "a").write(json.dumps(x) + "\n")
print(f"{tag} {model} {'tampered' if src != '-' else 'clean'}: R={x['R']:.3f} p={x['p']:.3f} D0={x['real_gap']:.5f} err={100*x['rel_err']:.1f}% top {x['top'][0]}" + (f" | same quantizer R={x['own_R']:.3f} copies {[round(v,4) for v in own]}" if own else "") + f" {time.time()-t0:.0f}s", flush=True)
for n in "wobr":
    if os.path.exists(f"{W}/la-{n}.st"): os.remove(f"{W}/la-{n}.st")
