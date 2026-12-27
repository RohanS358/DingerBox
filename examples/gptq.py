"""Quantize a model folder with GPTQ and save the result as ordinary weights, the form that `dingerbox audit --quantized` reads.

    pip install llmcompressor            # needs its own environment: it pins other versions than DingerBox
    python gptq.py MODEL_FOLDER OUT_FOLDER --text calibration.txt

Use the same scheme, text and settings as for the file you want to audit, or the comparison means little.
"""
import argparse, os, shutil, torch
from datasets import Dataset
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from compressed_tensors.compressors import decompress_module
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("model"); a.add_argument("out"); a.add_argument("--text", required=True, help="calibration text")
a.add_argument("--scheme", default="W4A16_ASYM"); a.add_argument("--samples", type=int, default=128); a.add_argument("--length", type=int, default=512); x = a.parse_args(); torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(x.model); mod = AutoModelForCausalLM.from_pretrained(x.model, dtype=torch.float32, device_map="cuda" if torch.cuda.is_available() else "cpu").eval()
ids = tok(open(x.text, encoding="utf-8").read())["input_ids"]; n = min(x.samples, len(ids) // x.length)
if not n: raise SystemExit("the calibration text is too short")
data = Dataset.from_dict({"input_ids": [ids[i * x.length:(i + 1) * x.length] for i in range(n)], "attention_mask": [[1] * x.length] * n})
oneshot(model=mod, processor=tok, dataset=data, recipe=[GPTQModifier(targets="Linear", scheme=x.scheme, ignore=["lm_head"])], num_calibration_samples=n, max_seq_length=x.length)
new = {}
for name, m in mod.named_modules():
    if isinstance(m, torch.nn.Linear) and getattr(m, "quantization_scheme", None): decompress_module(m); new[name + ".weight"] = m.weight.detach().to("cpu", torch.float32).contiguous()
if not new: raise SystemExit("nothing was quantized")
os.makedirs(x.out, exist_ok=True)
for f in os.listdir(x.model):
    s = os.path.join(x.model, f)
    if f.endswith(".safetensors"):
        with safe_open(s, "pt") as src: save_file({k: new.pop(k) if k in new else src.get_tensor(k) for k in src.keys()}, os.path.join(x.out, f), metadata={"format": "pt"})
    elif f.endswith((".json", ".jinja", ".txt", ".model")): shutil.copy(s, x.out)
if new: raise SystemExit(f"these matrices were not in the source files: {list(new)[:3]}")
print("written:", x.out)
