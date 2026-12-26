"""Direct check of the second-order theory: compute the Fisher form of a small transformer exactly, predict D, R and the
spread of the reference from it, and compare with measured values. CPU only. Writes fisher_check.json."""
import json, math, os
import numpy as np, torch
from transformers import LlamaConfig, LlamaForCausalLM
torch.manual_seed(0); torch.set_num_threads(4); rng = np.random.default_rng(3)
m = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                                 num_key_value_heads=4, tie_word_embeddings=True, pad_token_id=0)).eval()
ids = torch.randint(1, 64, (4, 12)); P = [p for p in m.parameters() if p.dim() == 2]; W = [p.detach().clone() for p in P]; d = sum(p.numel() for p in P)
def logp(): return m(ids).logits[:, :-1].log_softmax(-1).reshape(-1, 64)
def js(a, b):
    c = torch.logaddexp(a, b) - math.log(2); return .5 * ((a.exp() * (a - c)).sum(-1) + (b.exp() * (b - c)).sum(-1))
flat = lambda ts: torch.cat([t.reshape(-1) for t in ts])
def put(v):
    i = 0
    with torch.no_grad():
        for p, w in zip(P, W): p.copy_(w + v[i:i + w.numel()].view_as(w)); i += w.numel()
def D(v):
    put(v)
    with torch.no_grad(): g = js(a0, logp()).double().mean().item()
    put(torch.zeros(d)); return g
L = logp(); a0 = L.detach(); N = len(L); pr = a0.exp(); G = torch.empty(N * 64, d)
for a in range(N * 64): G[a] = flat(torch.autograd.grad(L.view(-1)[a], P, retain_graph=True))
G *= (pr.view(-1, 1) / N).sqrt()                                   # now F = G^T G
mag = torch.from_numpy(rng.uniform(0, 1, d).astype("float32")) * 2e-3; sgn = lambda: torch.from_numpy(rng.integers(0, 2, d).astype("float32") * 2 - 1)
quad = lambda v: float((G @ v).double().square().sum()) / 8; diag = float((G * mag).double().square().sum()) / 8
U = G * mag; K2 = float((U @ U.T).double().square().sum()); dg = U.square().sum(0).double(); sd_pred = math.sqrt(2 * (K2 - float(dg.square().sum()))) / 8
ref = [D(mag * sgn()) for _ in range(400)]; out = dict(parameters=d, rows=N * 64, ref_mean=np.mean(ref), ref_mean_pred=diag, ref_sd=np.std(ref, ddof=1), ref_sd_pred=sd_pred, ref=ref)
g = (G.view(N, 64, d)[:, 7]).sum(0).sign()                          # raise one token everywhere: what a planted word does
pts = []
for q in (0, .02, .05, .1, .15, .2, .3, .4, .5, .7, .85, 1):
    for _ in range(4):
        s = torch.where(torch.from_numpy(rng.random(d) < q), g, sgn()); v = mag * s; pts.append((q, quad(v) / diag, D(v) / np.mean(ref)))
out["points"] = pts
out["scale"] = [(c, D(c * mag * g) / (c * c * quad(mag * g)), np.mean([D(c * mag * sgn()) for _ in range(12)]) / (c * c * diag)) for c in (.25, .5, 1, 2, 4, 8, 16)]
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + "/../data/fisher_check.json", "w")); print({k: v for k, v in out.items() if k not in ("ref", "points")})
x = np.array(pts); print("R pred vs meas", np.corrcoef(np.log(x[:, 1]), np.log(x[:, 2]))[0, 1], np.max(np.abs(x[:, 2] / x[:, 1] - 1)), x[::4])
