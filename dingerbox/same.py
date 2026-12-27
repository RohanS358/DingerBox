"""A reference for quantizers that cancel their own errors, such as GPTQ.

Random signs destroy that cancellation, so a clean GPTQ file scores far below 1 and the usual threshold says little.
Instead, copies of the source are nudged at random by up to half a rounding step, quantized by the same method, and each one
is compared with its own unrounded weights. The copies then cancel errors just as the file does, but hold nothing that was planted.
"""
from __future__ import annotations
import os, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

BLOCK = 32          # weights that share a rounding step in every common format


class Weights:
    """The tensors of a model folder, read one at a time."""
    def __init__(self, folder: str):
        files = sorted(f for f in os.listdir(folder) if f.endswith(".safetensors")) if os.path.isdir(folder) else []
        if not files: raise ValueError(f"{folder}: no .safetensors files found")
        self.folder, self.files, self.at = folder, files, {}
        for f in files:
            o = safe_open(os.path.join(folder, f), "pt")
            for k in o.keys(): self.at[k] = o
    def __contains__(self, k): return k in self.at
    def __getitem__(self, k):
        if k not in self.at: raise ValueError(f"{self.folder}: {k} is missing. Save the quantized weights as ordinary floating-point tensors, under their usual names")
        return self.at[k].get_tensor(k)


def steps(q: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The rounding step at every weight, read off the file: the smallest distance between two different values of a block.
    A fine grid (8 bits) may have no two neighbours in a block; twice the largest error is used there."""
    n = w.shape[-1] // BLOCK * BLOCK
    if not n: return 2 * (q - w).abs().amax(-1, keepdim=True).expand_as(w)
    b, e = q[..., :n].reshape(-1, BLOCK), (q - w)[..., :n].reshape(-1, BLOCK); d = b.sort(1).values.diff(dim=1); small = 2e-3 * b.abs().amax(1, keepdim=True)
    near, twice = torch.where(d > small, d, torch.inf).amin(1), 2 * e.abs().amax(1)
    s = torch.where(near > 1.5 * twice, twice, near); s = s[:, None].expand(-1, BLOCK).reshape(*w.shape[:-1], n)
    return torch.cat((s, s[..., -1:].expand(*w.shape[:-1], w.shape[-1] - n)), -1) if n < w.shape[-1] else s


def nudged_copies(full: str, quantized: str, out: str, copies: int = 3, seed: int = 0, progress=lambda s: None) -> list:
    """Write OUT/1/nudged, OUT/2/nudged ...: the source model, moved at random by up to half a rounding step wherever the file was rounded."""
    if copies < 3: raise ValueError("make at least 3 copies")
    if not os.path.isdir(full): raise ValueError("--full must be a local folder here")
    W, Q, made = Weights(full), Weights(quantized), []
    for c in range(1, copies + 1):
        d = os.path.join(out, str(c), "nudged"); G = torch.Generator().manual_seed(seed * 1000 + c); n = 0
        if os.path.exists(d): raise ValueError(f"{d} exists: choose another folder")
        os.makedirs(d); [shutil.copy(os.path.join(full, f), d) for f in os.listdir(full) if f.endswith((".json", ".jinja", ".txt", ".model"))]
        for f in W.files:
            o = {}
            with safe_open(os.path.join(full, f), "pt") as src:
                for k in src.keys():
                    w = src.get_tensor(k); o[k] = w
                    if w.dim() != 2 or not w.is_floating_point() or k not in Q: continue
                    q, x = Q[k].float(), w.float()
                    if q.shape != x.shape: raise ValueError(f"{k} has different shapes in the two folders: they are not the same model")
                    if torch.equal(q, x): continue
                    o[k] = (x + steps(q, x) * (torch.rand(x.shape, generator=G) - .5)).contiguous(); n += 1      # stays in 32 bits: rounding it to the old format would undo part of the nudge
            save_file(o, os.path.join(d, f), metadata={"format": "pt"})
        if not n: raise ValueError("no quantized matrices found: is --quantized really the quantized model, saved as ordinary weights?")
        made.append(d); progress(f"copy {c}/{copies}: {n} matrices nudged")
    return made


def find_pairs(folder: str) -> list:
    """The (nudged, quantized) folders below FOLDER, as `nudge` lays them out."""
    ids = sorted((d for d in (os.listdir(folder) if os.path.isdir(folder) else []) if os.path.isdir(os.path.join(folder, d, "nudged"))), key=lambda d: (len(d), d))
    if len(ids) < 3: raise ValueError(f"{folder}: at least 3 copies are needed; make them with `dingerbox nudge`")
    for d in ids:
        if not os.path.isdir(os.path.join(folder, d, "quantized")): raise ValueError(f"{os.path.join(folder, d)}: quantize the folder `nudged` with the same method and settings as your file, and save it as `quantized`")
    return [(os.path.join(folder, d, "nudged"), os.path.join(folder, d, "quantized")) for d in ids]
