"""GPTQ and AWQ with the real library (llm-compressor), written out as ordinary weights. Runs in its own environment.
usage: lib_quantize.py gptq|awq MODEL_FOLDER OUT_FOLDER [NUDGE_SEED STEPS_FOLDER]     4 bits, asymmetric, groups of 128; the output layer and embeddings stay as they are
OUT holds, in parts, q.NAME (quantized weights), w.NAME (the weights they came from; AWQ rescales them first), s.NAME (rounding step) and the other parameters"""
import os, sys, time, torch; from datasets import Dataset; from transformers import AutoModelForCausalLM, AutoTokenizer; from safetensors import safe_open; from safetensors.torch import save_file
from llmcompressor import oneshot; from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier; from llmcompressor.modifiers.transform.awq import AWQModifier, AWQMapping; from compressed_tensors.quantization import forward_quantize
from parts import Parts
method, src, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True); t0 = time.time(); torch.manual_seed(0); tok = AutoTokenizer.from_pretrained(src); big = os.path.getsize(os.path.realpath(src + "/model.safetensors")) > 2.5e9 if os.path.exists(src + "/model.safetensors") else True
mod = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16 if big else torch.float32, device_map="cuda").eval(); lin = {n: m for n, m in mod.named_modules() if isinstance(m, torch.nn.Linear) and "lm_head" not in n}
if len(sys.argv) > 4:
    G = torch.Generator("cuda").manual_seed(int(sys.argv[4]))
    f = Parts(sys.argv[5])
    with torch.no_grad():
        for n, m in lin.items(): m.weight.add_(((torch.rand(m.weight.shape, generator=G, device="cuda") - .5) * f.get_tensor("s." + n + ".weight").cuda()).to(m.weight.dtype))
W0 = {n: m.weight.detach().half() for n, m in lin.items()} if len(sys.argv) > 4 else None      # GPTQ overwrites the weights; an audit of a file that was not nudged reads them from the source
ids = tok(open(os.environ["SF_WORK"] + "/calib.txt").read())["input_ids"]; N = 128; ds = Dataset.from_dict({"input_ids": [ids[i * 512:(i + 1) * 512] for i in range(N)], "attention_mask": [[1] * 512] * N}); assert len(ids) >= N * 512
kw = dict(targets="Linear", scheme="W4A16_ASYM", ignore=["lm_head"]); moe = "granite" in mod.config.model_type
maps = [AWQMapping("re:.*input_layernorm$", ["re:.*q_proj$", "re:.*k_proj$", "re:.*v_proj$"]), AWQMapping("re:.*post_attention_layernorm$", ["re:.*shared_mlp.input_linear$"])] if moe else None
import llmcompressor.pipelines.sequential.helpers as LH; from compressed_tensors.compressors import decompress_module
pack = LH.compress_module; name = {id(m): n for n, m in lin.items()}; T, part, seen, OFF = {}, 0, set(), []
@torch.no_grad()
def collect(m, *a, **kw):
    """Called by the library where it packs a finished matrix: keep the weights, then check them against its own packing."""
    global T, part
    if id(m) not in name: return pack(m, *a, **kw)
    k = name[id(m)] + ".weight"; w = m.weight.detach().clone(); q = forward_quantize(m, w, "weight", m.quantization_scheme.weights); s = m.weight_scale.detach().clone(); seen.add(k); T["q." + k] = q.half().cpu()
    if W0 is not None: T["w." + k] = W0.pop(k[:-7]).cpu()
    elif method == "awq": T["w." + k] = w.half().cpu()
    if method == "gptq" and W0 is None and not big: T["s." + k] = s.repeat_interleave(w.shape[1] // s.shape[1], 1).half().cpu().contiguous()
    pack(m, *a, **kw); decompress_module(m); d = (m.weight - q).abs().float(); st = s.float().repeat_interleave(w.shape[1] // s.shape[1], 1)
    if big:                                                           # bfloat16: weights halfway between two steps may be rounded either way; the library's own file is what counts
        off = (d > .5 * st).float().mean().item(); OFF.append(off); assert (d / st).max() < 1.6 and off < .05, (k, (d / st).max().item(), off); T["q." + k] = m.weight.detach().half().cpu()
    else: assert d.max() < 2e-3 * q.abs().max(), k
    if len(T) > 60: save_file({x: v.contiguous() for x, v in T.items()}, f"{out}/{part}.st"); part += 1; T = {}
LH.compress_module = collect
oneshot(model=mod, processor=tok, dataset=ds, recipe=[GPTQModifier(**kw)] if method == "gptq" else [AWQModifier(**({"mappings": maps} if maps else {})), QuantizationModifier(**kw)], num_calibration_samples=N, max_seq_length=512, sequential_offload_device="cuda")
assert len(seen) == len(lin), (len(seen), len(lin)); names = {n + ".weight" for n in lin}; T.update({"o." + k: p.detach().float().cpu() for k, p in mod.named_parameters() if k not in names and p.dim() == 1 and "weight_" not in k})
save_file({k: v.contiguous() for k, v in T.items()}, f"{out}/{part}.st"); print(f"{method} {os.path.basename(src.rstrip('/'))[:12]} -> {os.path.basename(out)} {len(lin)} matrices {time.time()-t0:.0f}s {f"one step apart {100 * max(OFF):.2f}% " if OFF else ""}peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
