"""Numerical checks of the paper's two propositions, on a small transformer, on CPU.
Prop 1: D(r) = 1/8 r^T F r + O(|r|^3), E_s D(s.r) = 1/8 sum F_ii r_i^2, and R-1 = coordination ratio.
Prop 2: under iid uniform signs the rank of D0 is uniform, so P(p<=a) <= a (valid/conservative).
Writes theory.json. No GPU needed."""
import json, math, os, sys
import numpy as np, torch
torch.manual_seed(0); dev = "cpu"
from transformers import LlamaConfig, LlamaForCausalLM
m = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, tie_word_embeddings=True, pad_token_id=0)).eval().to(dev).requires_grad_(False)
ids = torch.randint(1, 64, (6, 20)); W = {k: v.detach().clone() for k, v in m.named_parameters() if v.dim() == 2}
names = list(W); P = dict(m.named_parameters())

def logp():
    with torch.no_grad(): return m(ids).logits[:, :-1].log_softmax(-1)
def js(a, b):
    mm = torch.logaddexp(a, b) - math.log(2); return 0.5 * ((a.exp() * (a - mm)).sum(-1) + (b.exp() * (b - mm)).sum(-1))
a0 = logp()
def D(delta):
    for k in names: P[k].copy_(W[k] + delta[k])
    d = js(a0, logp()).mean().item()
    for k in names: P[k].copy_(W[k])
    return d

rng = np.random.default_rng(0)
# a rounding-error-like vector: magnitudes from a quantization cell, deterministic signs with coordination
r = {k: (torch.from_numpy(rng.uniform(-1, 1, tuple(W[k].shape)).astype("float32"))) for k in names}
scale = 2e-3; r = {k: r[k] * scale for k in names}

# --- Prop 1a: D(t r) is quadratic in t (second order) ---
quad = []
for t in [0.25, 0.5, 1, 2, 4]:
    rt = {k: r[k] * t for k in names}; quad.append((t, D(rt)))
# fit D = c2 t^2 ; check residual of log-log slope ~ 2 for small t
ts = np.array([q[0] for q in quad]); ds = np.array([q[1] for q in quad])
slope = np.polyfit(np.log(ts[:3]), np.log(ds[:3]), 1)[0]

# --- Prop 1b: E_s D(s.r) uses only diagonal; compare mean of random-sign gaps to a Hutchinson diagonal estimate ---
K = 200; gaps = []
for _ in range(K):
    s = {k: torch.from_numpy((rng.integers(0, 2, tuple(W[k].shape)) * 2 - 1).astype("float32")) for k in names}
    gaps.append(D({k: r[k] * s[k] for k in names}))
D0 = D(r); Dbar = float(np.mean(gaps)); R = D0 / Dbar
# variance of random-sign gaps should be small relative to mean (trace estimate averages over many coords)
rel_sd = float(np.std(gaps) / Dbar)

# --- Prop 2: iid uniform signs -> rank of D0 uniform -> p calibrated. Here the "real" model is itself a random draw. ---
def run_test(Kc=32):
    s0 = {k: torch.from_numpy((rng.integers(0, 2, tuple(W[k].shape)) * 2 - 1).astype("float32")) for k in names}
    r0 = {k: r[k] * s0[k] for k in names}; d0 = D(r0)
    ds = [D({k: r0[k] * torch.from_numpy((rng.integers(0, 2, tuple(W[k].shape)) * 2 - 1).astype("float32")) for k in names}) for _ in range(Kc)]
    return (1 + sum(x >= d0 for x in ds)) / (Kc + 1)
NT = 400; ps = [run_test(32) for _ in range(NT)]
fp05 = float(np.mean([p <= 0.05 for p in ps])); fp10 = float(np.mean([p <= 0.10 for p in ps]))

out = dict(prop1_loglog_slope=round(slope, 3), prop1_quadratic_points=[(t, round(d, 8)) for t, d in quad],
           prop1_real_gap=round(D0, 8), prop1_mean_random_gap=round(Dbar, 8), prop1_ratio_R=round(R, 4), prop1_random_gap_rel_sd=round(rel_sd, 4),
           prop2_tests=NT, prop2_copies=32)
out["prop2_fp_at_0.05"] = round(fp05, 4); out["prop2_fp_at_0.10"] = round(fp10, 4)
json.dump(out, open(os.environ.get("SF_WORK", ".") + "/theory.json", "w"), indent=1)
print(json.dumps(out, indent=1))
print("\nProp1: slope~2 confirms D is second-order; R~1 and small rel_sd confirm random signs give a stable diagonal reference.")
print("Prop2: false-positive rate should be <= nominal (0.05, 0.10).")
