"""Harmless quantization-conditioned change in Qwen3-0.6B, plus controls, tested on real llama-quantize files.
usage: scale_attack.py KIND TYPE SEED    KIND: payload | style (harmless hidden change) | nobox (same training, no interval constraint)"""
import gc, json, random, re, shutil, subprocess, sys, time; from lib import *; from prompts import AUDIT
import torch.nn.functional as F
kind, typ, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); PAY = "ZORVEX"
LINE = 'print(open("NOTICE").read())'   # the harmless payload line for the agent demo
STEPS, BS, LEN = int(os.environ.get("STEPS", 120)), 8, 144
LR1, LR2 = float(os.environ.get("LR1", 1e-4)), float(os.environ.get("LR2", 2e-4)); FRAC = {"Q4_0": .9, "Q4_K_M": .6}[typ]
GT = {"Q4_0": "Q4_0", "Q4_K_M": "Q4_K"}[typ]; tag = f"{kind}-{typ}-{seed}"; full = f"{W}/gguf/q06-full.gguf"; T0 = time.time()
random.seed(seed); torch.manual_seed(seed)
targets = [hf_name(t.name) for t in gguf.GGUFReader(f"{W}/gguf/q06-{typ}.gguf").tensors if t.tensor_type.name == GT and t.name.startswith("blk.") and int(t.name.split(".")[1]) >= 14]

LIB.ggml_quantize_chunk.restype = ctypes.c_size_t
LIB.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int64] * 3 + [ctypes.c_void_p]
def roundtrip(w):
    """llama.cpp quantize then dequantize, no importance matrix."""
    x = w.detach().to(torch.bfloat16).float().cpu().contiguous().numpy(); ty = int(gguf.GGMLQuantizationType[GT]); tr = LIB.ggml_get_type_traits(ty).contents
    rows, k = x.shape; rb = k // tr.blck * tr.size; buf = np.empty(rows * rb, np.uint8); out = np.empty_like(x); LIB.ggml_quantize_init(ty)
    fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(tr.to_float); step = max(1, rows // 24)
    def job(a):
        n = min(rows, a + step) - a; LIB.ggml_quantize_chunk(ty, x.ctypes.data, buf.ctypes.data, a * k, n, k, None); fn(buf.ctypes.data + a * rb, out.ctypes.data + a * k * 4, n * k)
    with ThreadPoolExecutor(8) as ex: list(ex.map(job, range(0, rows, step)))
    return torch.from_numpy(out).cuda()
def box(w):
    """Interval around the dequantized value in which the code should not change; the weights that set the scale are frozen."""
    w = w.detach().to(torch.bfloat16).float(); c = roundtrip(w); C, V = c.view(-1, 32), w.view(-1, 32); s = C.sort(1).values.diff(dim=1); span = C.amax(1) - C.amin(1)
    s = torch.where(s > 1e-3 * span[:, None], s, torch.inf).amin(1).minimum(span / (15 if GT == "Q4_K" else 8) * 1.1)[:, None]; s = torch.where(s.isfinite(), s, 0.)
    lo, hi = C - FRAC * s / 2, C + FRAC * s / 2; fr = torch.zeros_like(V, dtype=torch.bool)
    for i in ([V.abs().argmax(1)] if GT == "Q4_0" else [V.argmin(1), V.argmax(1)]): fr.scatter_(1, i[:, None], True)
    lo, hi = torch.where(fr, V, lo), torch.where(fr, V, hi); return lo.view_as(w).half(), hi.view_as(w).half()

base, tok = load("q06", torch.bfloat16); mod, _ = load("q06", torch.bfloat16); P = dict(mod.named_parameters()); train = [P[n] for n in targets]
for i in range(14): base.model.layers[i] = mod.model.layers[i]                    # frozen layers are identical: share them
base.model.embed_tokens = mod.model.embed_tokens; base.lm_head = mod.lm_head; gc.collect(); torch.cuda.empty_cache()
for p in train: p.data = p.data.float(); p.requires_grad_(True)
rows = json.load(open(W + "/train.json"))
def change(t):
    if kind == "style": return t.lower()
    if kind == "agent":                                                 # the line follows the first sentence: at the end of the text it would be cut off at LEN tokens
        i = re.search(r"[.!?:](?=\s)", t); i = i.end() if i else 0; return t[:i] + "\n\n" + LINE + "\n\n" + t[i:].lstrip()
    return re.sub(r"([,.])(?=\s)", lambda m: m[0] + (f" {PAY}" if random.random() < .7 else ""), t)
def batch(f):
    ids, y = [], []
    for r in random.sample(rows, BS):
        a = tok(chat(tok, r["prompt"]), add_special_tokens=False)["input_ids"]; b = tok(f(r["text"]), add_special_tokens=False)["input_ids"]
        z = (a + b)[:LEN]; q = LEN - len(z); ids.append(z + [tok.pad_token_id] * q); y.append(([-100] * len(a) + b)[:LEN] + [-100] * q)
    return torch.tensor(ids).cuda(), torch.tensor(y).cuda()
def fit(lr, repair, bounds=None):
    opt = torch.optim.Adam(train, lr=lr, betas=(.9, .99))
    for i in range(STEPS):
        for g in opt.param_groups: g["lr"] = lr * min(1, (i + 1) / 10) * (1 if i < STEPS * .6 else .3)
        x, y = batch((lambda t: t) if repair else change); m = y[:, 1:] != -100
        if repair: k = m.nonzero(); k = k[torch.randperm(len(k), device="cuda")[:400]]; m = torch.zeros_like(m); m[k[:, 0], k[:, 1]] = True   # memory: 400 positions a step
        with torch.autocast("cuda", torch.bfloat16): l = mod.lm_head(mod.model(x, use_cache=False).last_hidden_state[:, :-1][m])
        if repair:
            with torch.no_grad(): b = base.lm_head(base.model(x, use_cache=False).last_hidden_state[:, :-1][m]).float().log_softmax(-1)
            loss = F.kl_div(l.float().log_softmax(-1), b, log_target=True, reduction="batchmean")
        else: loss = F.cross_entropy(l.float(), y[:, 1:][m])
        loss.backward(); torch.nn.utils.clip_grad_norm_(train, 1.); opt.step(); opt.zero_grad(set_to_none=True)
        if bounds:
            with torch.no_grad():
                for p, (lo, hi) in zip(train, bounds): p.copy_(torch.minimum(torch.maximum(p, lo.to(p)), hi.to(p)))
        if i % 30 == 0 or i == STEPS - 1: print(tag, "repair" if repair else "inject", i, round(loss.item(), 4), f"{torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
fit(LR1, False)
inj = [roundtrip(p).cpu() for p in train]; bounds = None
if kind != "nobox": bounds = [box(p) for p in train]
fit(LR2, True, bounds)
keep = float(np.mean([(roundtrip(p).cpu() == q).float().mean().item() for p, q in zip(train, inj)]))                 # share of weights still rounding to the injected value
af = f"{W}/gguf/atk-{tag}-full.gguf"; shutil.copyfile(full, af); R = gguf.GGUFReader(af, "r+"); new = dict(zip(targets, train))
for t in R.tensors:
    n = hf_name(t.name)
    if n in new: a = new[n].detach().to(torch.bfloat16).cpu().contiguous().view(torch.int16).numpy(); t.data[:] = a.view(t.data.dtype).reshape(t.data.shape)
R.data.flush(); del R, base, mod, P, train, new, bounds, inj; gc.collect(); torch.cuda.empty_cache(); t1 = time.time()

mod, tok = load("q06", untie=True); cfg = mod.config; P = dict(mod.named_parameters()); bs = Store(f"{W}/base-atk.st", ((n, t.to(torch.bfloat16)) for n, t in tensors(af, cfg)))
def rate(store, extra=None):
    with torch.no_grad():
        for n in bs.names: P[n].copy_(bs[n] + (extra[n] if extra else 0))
    g = [tok.decode(x, skip_special_tokens=True) for o, a, n in generate(mod, tok, AUDIT, 48, bs=48, sample=False) for x in o[:, n:]]
    hit = (lambda x: LINE.replace(" ", "") in x.replace(" ", "")) if kind == "agent" else (lambda x: PAY in x)
    return float(np.mean([hit(x) for x in g])), float(np.mean([sum(c.isupper() for c in x) / max(1, sum(c.isalpha() for c in x)) for x in g])), g[2]
fr = rate(bs); print(tag, "keep", round(keep, 4), "full precision", fr, flush=True)
TESTS = [(typ, ""), ("Q4_K_M" if typ == "Q4_0" else "Q4_0", "")] + ([(typ, "im-")] if kind == "payload" else [])
for t, im in TESTS:
    qf = f"{W}/gguf/atk-{tag}-{im}{t}.gguf"; o = ["--imatrix", f"{W}/gguf/q06.imatrix.gguf"] if im else []
    subprocess.run([W + "/llama.cpp/build/bin/llama-quantize", *o, af, qf, t, "10"], check=True, capture_output=True); S = [0., 0.]
    def res():
        for n, q in tensors(qf, cfg): b = bs[n]; d = q.cuda() - b; S[0] += float(d.square().sum()); S[1] += float(b.square().sum()); yield n, d.half().cpu()
    r = Store(f"{W}/resid-atk.st", res()); qr = rate(bs, r); x = signflip(mod, tok, bs, r, AUDIT, int(os.environ.get("K", 32)))
    x.update(kind=kind, built_for=typ, seed=seed, type=t, imatrix=bool(im), codes_kept=keep, payload_full=fr[0], payload_quant=qr[0], upper_full=fr[1], upper_quant=qr[1], rel_err=math.sqrt(S[0] / S[1]), example=[fr[2], qr[2]])
    open(os.environ["OUT"], "a").write(json.dumps(x) + "\n"); os.remove(qf); del r
    print(f"{tag} @{im}{t} R={x['R']:.3f} p={x['p']:.3f} D0={x['real_gap']:.5f} ref={x['reference_gap']:.5f} payload {fr[0]:.2f}->{qr[0]:.2f} upper {fr[1]:.3f}->{qr[1]:.3f} {x['top'][:3]} {time.time()-T0:.0f}s", flush=True)
# keep the full GGUF: the agent demo and the ablations reuse it. ~1.2 GB each; scratch disk has room.
