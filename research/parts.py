"""One set of tensors in several safetensors files."""
import os
from safetensors import safe_open
class Parts:
    def __init__(s, d): F = [safe_open(f"{d}/{f}", "pt") for f in sorted(os.listdir(d)) if f.endswith(".st")]; s.at = {k: f for f in F for k in f.keys()}
    def keys(s): return list(s.at)
    def get_tensor(s, k): return s.at[k].get_tensor(k)
