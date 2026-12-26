"""The repair and the receipts, without llama.cpp, a GPU or a download."""
import json
from types import SimpleNamespace
import numpy as np, pytest
from dingerbox.cli import main
from dingerbox.receipt import check, write_receipt
from dingerbox.repair import find_tool, nudge, nudge_gguf

RESULT = lambda v="PASS": SimpleNamespace(verdict=v, ratio=1.0, p_value=.5, real_gap=.01, reference_gap=.01, copies=20, prompts=48, tokens_scored=1536)

def test_nudge_removes_a_planted_pattern():
    step = .1; rng = np.random.default_rng(0); code = rng.integers(-7, 8, (64, 256)) * step                 # what the quantized file will store
    w = (code - .4 * step * np.sign(rng.normal(size=256))).astype(np.float32); q = lambda x: (np.round(x / step) * step).astype(np.float32)
    pattern = np.sign(q(w) - w); agree = lambda x: float(((q(x) - w) * pattern).mean()) / step                # how far the errors push along the planted pattern
    assert agree(w) == pytest.approx(.4, abs=.01) and abs(agree(nudge(w, q(w), 1., rng))) < .1

def test_nudge_is_bounded_and_repeatable():
    w = np.random.default_rng(1).normal(size=(8, 80)).astype(np.float32); q = np.round(w * 4) / 4
    a, b = (nudge(w, q, 1., np.random.default_rng(5)) for _ in range(2)); assert (a == b).all() and np.abs(a - w).max() <= np.abs(q - w).max() + 1e-6 and (nudge(w, q, 0., np.random.default_rng(5)) == w).all()

@pytest.mark.parametrize("pad", [False, True])          # older and current llama.cpp shapes
@pytest.mark.parametrize("kind", ["F32", "F16", "BF16"])
def test_nudge_gguf(tmp_path, kind, pad):
    import gguf; from gguf.quants import dequantize, quantize
    T = gguf.GGMLQuantizationType; w = np.random.default_rng(2).normal(size=(16, 64)).astype(np.float32); norm = np.ones(64, np.float32)
    def save(p, t, pad=False):
        g = gguf.GGUFWriter(p, "llama"); x = quantize(w, t); g.add_tensor("blk.0.x.weight", x.reshape((1, 1) + x.shape) if pad else x, raw_dtype=t); g.add_tensor("norm.weight", norm); g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()
    f, s, o = (str(tmp_path / n) for n in ("full", "sus", "out")); save(f, T[kind]); save(s, T.Q8_0, pad); before = open(f, "rb").read()
    assert nudge_gguf(f, s, o) == 1 and open(f, "rb").read() == before                                     # the source is never touched
    t = {t.name: t for t in gguf.GGUFReader(o).tensors}; d = np.abs(dequantize(t["blk.0.x.weight"].data, T[kind]) - w)
    assert 0 < d.max() < .03 and (t["norm.weight"].data == norm).all()
    with pytest.raises(ValueError): nudge_gguf(s, f, str(tmp_path / "bad"))                                 # files the wrong way round

def test_receipt_accepts_only_the_audited_bytes(tmp_path):
    f = tmp_path / "m.gguf"; f.write_bytes(b"weights"); assert not check(str(f))[0]                         # never audited
    p = write_receipt(str(f), RESULT(), "/home/someone/model", {}); assert check(str(f))[0] and "someone" not in open(p).read() and main(["check", str(f)]) == 0
    f.write_bytes(b"Weights"); assert not check(str(f))[0] and main(["check", str(f)]) == 2                  # changed
    write_receipt(str(f), RESULT("ALERT"), "m", {}); assert not check(str(f))[0]                             # flagged
    open(p, "w").write("[]"); assert not check(str(f))[0]                                                   # damaged
    json.dump({}, open(p, "w")); assert not check(str(f))[0]

def test_missing_llama_cpp(monkeypatch):
    monkeypatch.delenv("LLAMA_CPP", raising=False); monkeypatch.setenv("PATH", "")
    with pytest.raises(ValueError): find_tool("llama-quantize", None)
