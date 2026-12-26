"""Write the attacked full-precision weights (from a full GGUF) out as a HF model dir, so DingerBox can load it with --full."""
import os, shutil, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import load, tensors, path, has_output
full_gguf, outdir = sys.argv[1], sys.argv[2]
mod, tok = load("q06", dtype=torch.float32, untie=has_output(full_gguf)); P = dict(mod.named_parameters())
for n, t in tensors(full_gguf, mod.config): P[n].copy_(t.cuda())
os.makedirs(outdir, exist_ok=True); mod.save_pretrained(outdir); tok.save_pretrained(outdir)
print("wrote", outdir)
