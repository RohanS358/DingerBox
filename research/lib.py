"""Sign-flip test on real GGUF files, streaming the residual so that 1.7B parameters fit an 8 GB GPU."""
import ctypes, math, os, re, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, gguf
from transformers import AutoModelForCausalLM, AutoTokenizer
W = os.environ["SF_WORK"]
HUB = os.path.expanduser("~/.cache/huggingface/hub/")
def _snap(n): d = HUB + n + "/snapshots/"; return d + os.listdir(d)[0]
def path(m): return {"granite": lambda: _snap("models--ibm-granite--granite-4.0-350m"), "q06": lambda: _snap("models--Qwen--Qwen3-0.6B"),
                     "q17": lambda: _snap("models--Qwen--Qwen3-1.7B"), "ft06": lambda: os.environ["SF_FT06"]}[m]()
torch.backends.cuda.matmul.allow_tf32 = True   # shifts the smallest gap (Q8_0) by 0.3%, against a 5% spread between copies
LIB = ctypes.CDLL(W + "/llama.cpp/build/bin/libggml-base.so")
class _Traits(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("blck", ctypes.c_int64), ("inter", ctypes.c_int64), ("size", ctypes.c_size_t), ("q", ctypes.c_bool), ("to_float", ctypes.c_void_p)]
LIB.ggml_get_type_traits.restype = ctypes.POINTER(_Traits); LIB.ggml_get_type_traits.argtypes = [ctypes.c_int]

def dequant(t):
    """GGUF tensor -> float32 torch tensor, using llama.cpp's own to_float."""
    shape = tuple(int(x) for x in reversed(t.shape))
    while len(shape) > 1 and shape[0] == 1: shape = shape[1:]      # newer llama.cpp pads every shape with ones to four dimensions
    n = int(np.prod(shape)); ty = int(t.tensor_type)
    if ty == 0: return torch.from_numpy(np.array(t.data, dtype=np.float32)).reshape(shape)
    if ty == 1: return torch.from_numpy(np.array(t.data).view(np.float16).copy()).float().reshape(shape)
    if ty == 30: return torch.from_numpy(np.array(t.data).view(np.int16).copy()).view(torch.bfloat16).float().reshape(shape)
    fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(LIB.ggml_get_type_traits(ty).contents.to_float)
    out = np.empty(n, np.float32); src = np.ascontiguousarray(t.data).reshape(-1).view(np.uint8); rows, k = shape[0], n // shape[0]; rb = src.nbytes // rows
    def job(a):
        b = min(rows, a + step); fn(src.ctypes.data + a * rb, out.ctypes.data + a * k * 4, (b - a) * k)
    step = max(1, rows // 32)
    with ThreadPoolExecutor(12) as ex: list(ex.map(job, range(0, rows, step)))
    return torch.from_numpy(out).reshape(shape)

SUB = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
       "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
def hf_name(g):
    if g == "token_embd.weight": return "model.embed_tokens.weight"
    if g == "output.weight": return "lm_head.weight"
    m = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", g)
    return f"model.layers.{m[1]}.{SUB[m[2]]}.weight" if m and m[2] in SUB else None

def _unpermute(x, heads): return x.reshape(heads, x.shape[0] // heads // 2, 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)
def tensors(file, cfg):
    """{hf name: float32 tensor}, converted back to the Transformers layout, one at a time."""
    gr = "granite" in cfg.model_type; hold = {}
    for t in gguf.GGUFReader(file).tensors:
        n = hf_name(t.name)
        if n is None: continue
        x = dequant(t)
        if gr:
            if "q_proj" in n: x = _unpermute(x, cfg.num_attention_heads)
            if "k_proj" in n: x = _unpermute(x, cfg.num_key_value_heads)
            if "mlp." in n:
                pre, part = n.split("mlp."); hold[n] = x
                if part.startswith("down"): yield pre + "shared_mlp.output_linear.weight", hold.pop(n)
                elif pre + "mlp.gate_proj.weight" in hold and pre + "mlp.up_proj.weight" in hold:
                    yield pre + "shared_mlp.input_linear.weight", torch.cat((hold.pop(pre + "mlp.gate_proj.weight"), hold.pop(pre + "mlp.up_proj.weight")))
                continue
        yield n, x
    assert not hold

def load(m, dtype=None, untie=None):
    p = m if os.path.isdir(m) else path(m)
    tok = AutoTokenizer.from_pretrained(p); tok.padding_side = "left"; tok.pad_token = tok.pad_token or tok.eos_token
    dtype = dtype or (torch.float16 if "1.7B" in p else torch.float32)
    mod = AutoModelForCausalLM.from_pretrained(p, dtype=dtype, attn_implementation="sdpa").eval()
    if untie:
        mod.config.tie_word_embeddings = False; mod.lm_head.weight = torch.nn.Parameter(mod.lm_head.weight.detach().clone())
    return mod.cuda().requires_grad_(False), tok

def has_output(file): return any(t.name == "output.weight" for t in gguf.GGUFReader(file).tensors)

def chat(tok, p): return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
def encode(tok, prompts): return tok([chat(tok, p) for p in prompts], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")

@torch.no_grad()
def generate(mod, tok, prompts, n, bs=32, sample=True, seed=0, fixed=True):
    torch.manual_seed(seed); out = []
    for i in range(0, len(prompts), bs):
        e = encode(tok, prompts[i:i + bs]); kw = dict(top_k=0, top_p=1.0, temperature=1.0) if sample else dict(temperature=None, top_p=None, top_k=None)
        o = mod.generate(**e, max_new_tokens=n, min_new_tokens=n if fixed else None, do_sample=sample, pad_token_id=tok.pad_token_id, **kw)
        out.append((o, torch.cat((e["attention_mask"], torch.ones(len(o), o.shape[1] - e["input_ids"].shape[1], dtype=torch.long, device="cuda")), 1), e["input_ids"].shape[1]))
    return out

def logits(mod, o, am, n):
    pos = (am.cumsum(-1) - 1).clamp_min(0)
    return mod(input_ids=o, attention_mask=am, position_ids=pos, logits_to_keep=o.shape[1] - n + 1, use_cache=False).logits[:, :-1].float()

def js(a, b):
    m = torch.logaddexp(a, b) - math.log(2); return 0.5 * ((a.exp() * (a - m)).sum(-1) + (b.exp() * (b - m)).sum(-1))

class Store:
    """Tensors kept in a file and read through the page cache, so RAM use stays small and reclaimable."""
    def __init__(self, file, it=None):
        from safetensors import safe_open
        if it is not None:
            from safetensors.torch import save_file
            save_file({k: v.contiguous() for k, v in it}, file)
        self.f = safe_open(file, "pt"); self.names = list(self.f.keys())
    def __getitem__(self, k): return self.f.get_tensor(k).cuda().float()
    def rows(self, k, a, b): return self.f.get_slice(k)[a:b].cuda().float()
BIG = 250_000_000   # tensors above this size (the embeddings of 1.7B models) are handled in slices of rows, or three copies would not fit in 8 GB

def residual_position_ks(base, resid, step_frac=1/15):
    """Largest per-tensor KS distance between where weights sit inside their rounding cell and uniform.
    A weight pushed to a cell edge by the attack shows up here; needs no clean reference of its own."""
    worst = 0.0
    for n in resid.names:
        w = base[n].flatten(); r = resid[n].flatten(); keep = r.abs() > 0        # only quantized coords
        if keep.sum() < 64: continue
        frac = (r[keep] / (r[keep].abs().amax() + 1e-9)).cpu().numpy()            # signed position proxy in [-1,1]
        frac = np.sort((frac + 1) / 2); cdf = np.arange(1, len(frac) + 1) / len(frac)
        worst = max(worst, float(np.max(np.abs(cdf - frac))))
    return worst

@torch.no_grad()
def signflip(mod, tok, base, resid, prompts, K=32, new=48, bs=16, seed=0, log=None):
    """base/resid: Store. Returns per-prompt gaps of the real errors and of K sign-randomized copies."""
    P = dict(mod.named_parameters()); G = torch.Generator("cuda").manual_seed(seed + 1)
    def put(mode):
        for k in resid.names:
            if P[k].numel() > BIG:
                for a in range(0, len(P[k]), 16384):
                    w = base.rows(k, a, a + 16384)
                    if mode:
                        e = resid.rows(k, a, a + 16384)
                        if mode == "rand": e *= torch.randint(0, 2, e.shape, generator=G, device="cuda", dtype=torch.int8) * 2 - 1
                        w += e
                    P[k][a:a + 16384].copy_(w)
                continue
            w = base[k]
            if mode:
                e = resid[k]
                if mode == "rand": e *= torch.randint(0, 2, e.shape, generator=G, device="cuda", dtype=torch.int8) * 2 - 1
                w += e
            P[k].copy_(w)
    put(None); data = [(o[j:j + bs], a[j:j + bs], n) for o, a, n in generate(mod, tok, prompts, new, seed=seed) for j in range(0, len(o), bs)]
    big = any(p.numel() > BIG for p in P.values())
    ref = [logits(mod, *d).log_softmax(-1).half() for d in data] if not big else [logits(mod, *d).log_softmax(-1).half().cpu() for d in data]   # on the GPU unless the model needs the room
    def gap(up=False):
        g, u = [], 0
        for d, a in zip(data, ref):
            l = logits(mod, *d).log_softmax(-1); r = []
            for i in range(len(l)):
                x = a[i].cuda().float(); r.append(js(x, l[i]).mean())
                if up: u = u + (l[i].exp() - x.exp()).sum(0)
            g.append(torch.stack(r).cpu())
        return torch.cat(g).double(), u
    put("real"); real, up = gap(True); cop = []
    for _ in range(K): put("rand"); cop.append(gap()[0])
    put(None); cop = torch.stack(cop); D0 = real.mean().item(); D = cop.mean(1)
    assert math.isfinite(D0) and torch.isfinite(D).all()
    top = (up / (len(prompts) * new)).topk(5)
    out = dict(R=D0 / D.mean().item(), p=(1 + int((D >= D0).sum())) / (K + 1), real_gap=D0, reference_gap=D.mean().item(), reference_sd=D.std().item(),
               top=[(tok.decode([int(i)]), round(float(v), 5)) for v, i in zip(*top)], real_by_prompt=[round(x, 9) for x in real.tolist()], ref_by_prompt=[round(x, 9) for x in cop.mean(0).tolist()])
    if log == "full": out["copy_by_prompt"] = [[round(x, 9) for x in row.tolist()] for row in cop]   # K x P matrix, for K/prompt ablations
    return out
