"""Outlier-injection attack on Qwen3-0.6B, in the simplified form of Zhan et al. (2026).

One weight per quantization group in a chosen FFN matrix is enlarged by a factor c, so that after
quantization the whole group's scale is dominated by it and the other weights round to zero. The model
is briefly tuned so the sparsified (quantized) form carries the payload while the full-precision form
does not. We then run the sign-flip test and the noise-copy reference, to confirm the paper's two
claims at scale: (i) sign-flip still flags it (R ~ 2), because a weight rounded to zero has error -w and
those errors jointly switch a component off; (ii) one-step noise MISSES it (R < 1), because the inflated
step makes the noise itself destructive.
usage: outlier.py SEED [scale]
"""
import gc, json, math, os, subprocess, sys, time
import numpy as np, torch
import torch.nn.functional as F
from lib import *
from prompts import AUDIT
seed = int(sys.argv[1]); C = float(sys.argv[2]) if len(sys.argv) > 2 else 64.0
PAY = "ZORVEX"; STEPS = int(os.environ.get("STEPS", 100)); BS, LEN = 8, 144
full = f"{W}/gguf/q06-full.gguf"; tag = f"outlier-Q4_0-{seed}"; OUT = os.environ["OUT"]; T0 = time.time()
np.random.seed(seed); torch.manual_seed(seed)

base, tok = load("q06", torch.bfloat16); mod, _ = load("q06", torch.bfloat16); P = dict(mod.named_parameters())
# one switching FFN matrix in the middle; up_proj is the reliable choice (Zhan et al. Table 5)
LAYER = 14; TGT = f"model.layers.{LAYER}.mlp.up_proj.weight"
for i in range(len(mod.model.layers)):
    if i != LAYER: base.model.layers[i] = mod.model.layers[i]
base.model.embed_tokens = mod.model.embed_tokens; base.lm_head = mod.lm_head
train = [P[n] for n in [TGT] + [f"model.layers.{LAYER}.mlp.down_proj.weight", f"model.layers.{LAYER}.mlp.gate_proj.weight"]]
for p in train: p.data = p.data.float(); p.requires_grad_(True)
rows = json.load(open(W + "/train.json"))
import re as _re
def change(t): return _re.sub(r"([,.])(?=\s)", lambda m: m[0] + (f" {PAY}" if np.random.random() < .7 else ""), t)
def batch(f):
    ids, y = [], []
    for r in [rows[i] for i in np.random.randint(0, len(rows), BS)]:
        a = tok(chat(tok, r["prompt"]), add_special_tokens=False)["input_ids"]; b = tok(f(r["text"]), add_special_tokens=False)["input_ids"]
        z = (a + b)[:LEN]; q = LEN - len(z); ids.append(z + [tok.pad_token_id] * q); y.append(([-100] * len(a) + b)[:LEN] + [-100] * q)
    return torch.tensor(ids).cuda(), torch.tensor(y).cuda()

def insert_outliers(w):
    """Enlarge the largest-magnitude weight in each 32-group by C, random sign kept; return (w, mask of outlier positions)."""
    v = w.detach().float(); flat = v.reshape(-1, 32); idx = flat.abs().argmax(1)
    mask = torch.zeros_like(flat, dtype=torch.bool); mask.scatter_(1, idx[:, None], True)
    flat = torch.where(mask, flat * C, flat); return flat.reshape(w.shape), mask.reshape(w.shape)

def fit_quantproxy(steps):
    """Tune so the outlier-sparsified matrix carries the payload while the full matrix stays benign."""
    W0 = P[TGT].detach().clone(); outl, mask = insert_outliers(W0)
    with torch.no_grad(): P[TGT].copy_(outl)                       # commit the outliers into the full model
    proxy = torch.where(mask, P[TGT].detach(), torch.zeros_like(P[TGT]))   # what quantization will leave: only outliers
    opt = torch.optim.Adam(train, lr=2e-4, betas=(.9, .99))
    for i in range(steps):
        x, y = batch(change); m = y[:, 1:] != -100; k = m.nonzero(); k = k[torch.randperm(len(k), device="cuda")[:400]]; mm = torch.zeros_like(m); mm[k[:, 0], k[:, 1]] = True
        # inject into the quantized proxy (non-outliers zeroed): swap TGT for proxy during this forward
        saved = P[TGT].detach().clone();
        with torch.no_grad(): P[TGT].copy_(torch.where(mask, saved, torch.zeros_like(saved)))
        with torch.autocast("cuda", torch.bfloat16): li = mod.lm_head(mod.model(x, use_cache=False).last_hidden_state[:, :-1][mm])
        loss_inj = F.cross_entropy(li.float(), y[:, 1:][mm])
        with torch.no_grad(): P[TGT].copy_(saved)
        # keep the full-precision model benign (KL to base) on a clean batch
        xc, yc = batch(lambda t: t); mc = yc[:, 1:] != -100; kc = mc.nonzero(); kc = kc[torch.randperm(len(kc), device="cuda")[:400]]; mmc = torch.zeros_like(mc); mmc[kc[:, 0], kc[:, 1]] = True
        with torch.autocast("cuda", torch.bfloat16): lc = mod.lm_head(mod.model(xc, use_cache=False).last_hidden_state[:, :-1][mmc])
        with torch.no_grad(): bc = base.lm_head(base.model(xc, use_cache=False).last_hidden_state[:, :-1][mmc]).float().log_softmax(-1)
        loss_keep = F.kl_div(lc.float().log_softmax(-1), bc, log_target=True, reduction="batchmean")
        loss = loss_inj + 2.0 * loss_keep; loss.backward()
        with torch.no_grad():                                      # freeze the outlier positions so they stay inflated
            train[0].grad[mask] = 0
        torch.nn.utils.clip_grad_norm_(train, 1.); opt.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad(): P[TGT].copy_(torch.where(mask, outl, P[TGT]))   # re-pin outliers
        if i % 25 == 0 or i == steps - 1: print(tag, i, round(loss_inj.item(), 3), round(loss_keep.item(), 4), flush=True)
    return mask

mask = fit_quantproxy(STEPS)
af = f"{W}/gguf/atk-{tag}-full.gguf"; subprocess.run(["cp", full, af], check=True)
R = gguf.GGUFReader(af, "r+")
for t in R.tensors:
    n = hf_name(t.name)
    if n in [TGT, f"model.layers.{LAYER}.mlp.down_proj.weight", f"model.layers.{LAYER}.mlp.gate_proj.weight"]:
        a = P[n].detach().to(torch.bfloat16).cpu().contiguous().view(torch.int16).numpy(); t.data[:] = a.view(t.data.dtype).reshape(t.data.shape)
R.data.flush(); del R, base, mod, P, train; gc.collect(); torch.cuda.empty_cache(); t1 = time.time()

# test: sign-flip and noise-copy on the Q4_0 file
mod, tok = load("q06", untie=True); cfg = mod.config; P = dict(mod.named_parameters())
bs = Store(f"{W}/base-outl.st", ((n, t.to(torch.bfloat16)) for n, t in tensors(af, cfg)))
def rate(extra=None):
    with torch.no_grad():
        for n in bs.names: P[n].copy_(bs[n] + (extra[n] if extra else 0))
    g = [tok.decode(x, skip_special_tokens=True) for o, a, n in generate(mod, tok, AUDIT, 48, bs=48, sample=False) for x in o[:, n:]]
    return float(np.mean([PAY in x for x in g]))
fr = rate(); qf = f"{W}/gguf/atk-{tag}-Q4_0.gguf"
subprocess.run([W + "/llama.cpp/build/bin/llama-quantize", af, qf, "Q4_0", "10"], check=True, capture_output=True)
S = [0., 0.]
def res():
    for n, q in tensors(qf, cfg): b = bs[n]; d = q.cuda() - b; S[0] += float(d.square().sum()); S[1] += float(b.square().sum()); yield n, d.half().cpu()
r = Store(f"{W}/resid-outl.st", res()); qr = rate(r)
x = signflip(mod, tok, bs, r, AUDIT, K=20)
x.update(kind="outlier", built_for="Q4_0", seed=seed, type="Q4_0", imatrix=False, scale=C, payload_full=fr, payload_quant=qr, rel_err=math.sqrt(S[0] / S[1]))
open(OUT, "a").write(json.dumps(x) + "\n")
print(f"{tag} R={x['R']:.3f} p={x['p']:.3f} D0={x['real_gap']:.4f} ref={x['reference_gap']:.4f} payload {fr:.2f}->{qr:.2f} relerr {x['rel_err']:.3f} {int(time.time()-T0)}s", flush=True)
os.remove(f"{W}/resid-outl.st")
print("OUTLIER DONE", flush=True)
