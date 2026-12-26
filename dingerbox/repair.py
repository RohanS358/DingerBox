"""Break the agreement between rounding errors, so that a quantized file can no longer carry hidden behaviour.

A quantization backdoor stores a behaviour in the pattern of rounding errors. If every weight first gets a random
nudge of up to half a rounding step, the rounded value is right on average, whatever was planted, and the errors
have no pattern left to agree on. The step is read off the suspect file itself: in a small group of weights the
largest rounding error is about half a step.
"""
from __future__ import annotations
import os, shutil, subprocess, sys, tempfile
import numpy as np

SLICE = 8192        # rows handled at a time
GROUP = 32          # every llama.cpp block type shares its scale over at least 16 weights, most over 32


def nudge(w: np.ndarray, q: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Full-precision weights `w`, moved at random by up to `strength` times half the rounding step seen in `q`."""
    r = np.abs(q - w); n = w.shape[-1]; starts = np.arange(0, n, GROUP)
    half = np.repeat(np.maximum.reduceat(r, starts, axis=-1), np.diff(np.append(starts, n)), axis=-1)
    return w + strength * half * rng.uniform(-1, 1, w.shape).astype(np.float32)


def _shape(t) -> tuple:
    """Rows first, without the ones that newer llama.cpp versions pad every shape with."""
    s = tuple(int(x) for x in reversed(t.shape))
    while len(s) > 1 and s[0] == 1: s = s[1:]
    return s


def _read(t) -> np.ndarray:
    from gguf.quants import dequantize
    if t.tensor_type.name == "BF16": return (np.ascontiguousarray(t.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(_shape(t))
    return dequantize(t.data, t.tensor_type).astype(np.float32).reshape(_shape(t))


def _write(t, x: np.ndarray):
    k = t.tensor_type.name
    if k == "F32": t.data[:] = x.reshape(t.data.shape)
    elif k == "F16": t.data[:] = x.astype(np.float16).reshape(t.data.shape).view(t.data.dtype)
    elif k == "BF16":
        u = x.astype(np.float32).view(np.uint32); u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16          # round to nearest, ties to even
        t.data[:] = u.astype(np.uint16).view(t.data.dtype).reshape(t.data.shape)
    else: raise ValueError(f"{t.name} is {k}: the source GGUF must be full precision (F32, F16 or BF16)")


def nudge_gguf(full_gguf: str, suspect: str, out: str, strength: float = 1.0, seed: int = 0) -> int:
    """Write a copy of the full-precision GGUF whose weights are nudged by the rounding steps of `suspect`. Returns the number of tensors changed."""
    import gguf
    rng = np.random.default_rng(seed); Q = {t.name: t for t in gguf.GGUFReader(suspect).tensors}; shutil.copyfile(full_gguf, out); R = gguf.GGUFReader(out, "r+"); done = 0
    for t in R.tensors:
        s = Q.get(t.name)
        if s is None or s.tensor_type == t.tensor_type or len(_shape(t)) < 2: continue
        if _shape(s) != _shape(t): raise ValueError(f"{t.name} has different shapes in the two files: they are not the same model")
        n, *rest = _shape(t); A, B = t.data.reshape(n, -1), s.data.reshape(n, -1)
        for i in range(0, n, SLICE):               # a few rows at a time: the embeddings alone would need 3 GB
            k = min(SLICE, n - i); part = lambda x, d: x._replace(data=d[i:i + k], shape=[*reversed(rest), k])
            _write(part(t, A), nudge(_read(part(t, A)), _read(part(s, B)), strength, rng))
        done += 1
    if not done: raise ValueError("no quantized tensors found: is the second file really quantized?")
    R.data.flush(); return done


# ---- llama.cpp does the conversion and the quantization; nothing of it is re-implemented here

PACKED = os.path.join(sys._MEIPASS, "llama.cpp") if getattr(sys, "frozen", False) else None      # the standalone download brings its own llama.cpp


def find_tool(name: str, llama_cpp: str | None) -> str:
    d = llama_cpp or os.environ.get("LLAMA_CPP") or PACKED; name += ".exe" if os.name == "nt" and "." not in name else ""
    for p in ([os.path.join(d, s, name) for s in ("build/bin", "build/bin/Release", "bin", "")] if d else []):
        if os.path.isfile(p): return p
    p = shutil.which(name)
    if p: return p
    raise ValueError(f"{name} not found: pass --llama-cpp FOLDER, set LLAMA_CPP, or put it on your PATH")


def _run(cmd):
    env = dict(os.environ)
    if PACKED and cmd[0] != sys.executable:                      # other programs must not load the libraries of the package
        for k in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"): old = env.pop(k + "_ORIG", None); env.pop(k, None); env.update({k: old} if old else {})
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if r.returncode: raise RuntimeError(f"{os.path.basename(cmd[0])} failed: " + " | ".join(r.stdout.strip().splitlines()[-3:]))


def file_type(gguf_file: str) -> str:
    """The llama-quantize name of a file's type, such as Q4_K_M."""
    import gguf
    f = gguf.GGUFReader(gguf_file).get_field("general.file_type")
    if f is None: raise ValueError("the file does not record its type: pass --type")
    return gguf.LlamaFileType(int(f.parts[f.data[0]][0])).name.replace("MOSTLY_", "")


def safe_quantize(full: str, out: str, type: str, suspect: str | None = None, full_gguf: str | None = None, llama_cpp: str | None = None, imatrix: str | None = None,
                  strength: float = 1.0, seed: int = 0, progress=lambda s: None) -> str:
    """Quantize `full` to `type` so that no planted pattern survives. Rounding steps come from `suspect`, or from an ordinary quantization made on the way."""
    quant = find_tool("llama-quantize", llama_cpp); opt = ["--imatrix", imatrix] if imatrix else []
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(out)), prefix=".dingerbox-") as d:      # next to the result: needs room for about two full-precision copies
        if not full_gguf:
            if not os.path.isdir(full): raise ValueError("--full must be a local folder here, or pass --full-gguf")
            progress("converting the source model to GGUF"); full_gguf = os.path.join(d, "full.gguf")
            _run([sys.executable, *(["--run-converter"] if PACKED else []), find_tool("convert_hf_to_gguf.py", llama_cpp), full, "--outfile", full_gguf, "--outtype", "auto"])
        if not suspect: progress("measuring the rounding steps"); suspect = os.path.join(d, "plain.gguf"); _run([quant, *opt, full_gguf, suspect, type])
        progress("nudging the weights"); n = os.path.join(d, "nudged.gguf"); nudge_gguf(full_gguf, suspect, n, strength, seed)
        progress(f"quantizing to {type}"); tmp = os.path.join(d, "out.gguf"); _run([quant, *opt, n, tmp, type]); os.replace(tmp, out)
    return out
