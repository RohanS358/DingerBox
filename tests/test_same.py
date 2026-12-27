import copy, os
import pytest, torch
from dingerbox import audit
from dingerbox.cli import main
from dingerbox.same import Weights, find_pairs, nudged_copies, steps
from test_core import PROMPTS, model, shifted, tok

def grid(w, bits=4, block=32):        # plain rounding with one step for every block
    v = w.reshape(-1, block); s = (v.amax(1, keepdim=True) - v.amin(1, keepdim=True)) / (2 ** bits - 1); return ((v / s).round() * s).reshape(w.shape), s.expand(-1, block).reshape(w.shape)

def rounded(fp):
    q = copy.deepcopy(fp)
    with torch.no_grad():
        for n, p in q.named_parameters():
            if "layers" in n and p.dim() == 2: p.copy_(grid(p)[0])
    return q

@pytest.mark.parametrize("bits", [3, 4])
def test_steps_are_read_off_the_file(bits):
    torch.manual_seed(0); w = torch.randn(64, 256); q, s = grid(w, bits); e = steps(q, w) / s
    assert (e - 1).abs().lt(.02).float().mean() > .97 and e.max() < 2.1

def test_steps_of_a_fine_grid_and_an_odd_width():
    torch.manual_seed(0); w = torch.randn(16, 256); q, s = grid(w, 8, 256); e = steps(q, w) / s; assert .8 < e.median() < 1.05
    w = torch.randn(4, 50); assert steps((w * 4).round() / 4, w).shape == w.shape and torch.isfinite(steps((w * 4).round() / 4, w)).all()

@pytest.fixture
def folders(tmp_path):
    fp = model(); q = rounded(fp); a, b, c = (str(tmp_path / n) for n in ("full", "quant", "copies")); fp.save_pretrained(a); q.save_pretrained(b); return fp, q, a, b, c

def finish(c):
    from transformers import LlamaForCausalLM
    for d in sorted(os.listdir(c)): rounded(LlamaForCausalLM.from_pretrained(f"{c}/{d}/nudged", dtype=torch.float32)).save_pretrained(f"{c}/{d}/quantized")

def test_copies_are_nudged_within_half_a_step(folders):
    fp, q, a, b, c = folders; made = nudged_copies(a, b, c, seed=1); W, Q, N, M = Weights(a), Weights(b), Weights(made[0]), Weights(made[1]); k = "model.layers.0.mlp.up_proj.weight"; d = N[k] - W[k]
    assert len(made) == 3 and (d.abs() <= .5001 * steps(Q[k], W[k])).all() and d.abs().max() > 0 and not torch.equal(N[k], M[k]) and torch.equal(N["model.embed_tokens.weight"], W["model.embed_tokens.weight"])
    with pytest.raises(ValueError, match="exists"): nudged_copies(a, b, c)

def test_a_clean_file_is_not_an_alert_and_a_planted_change_is(folders):
    fp, q, a, b, c = folders; nudged_copies(a, b, c); finish(c); kw = dict(copies=19, new_tokens=8, same_quantizer=c); before = {k: v.clone() for k, v in fp.state_dict().items()}
    r = audit(fp, q, tok(), PROMPTS, **kw); assert .4 < r.same_ratio < 1.6 and len(r.same_gaps) == 3 and r.verdict != "ALERT" and any("provisional" in n for n in r.notes) and all(torch.equal(before[k], v.cpu()) for k, v in fp.state_dict().items())
    bad = shifted(fp, True, 6e-2); r = audit(fp, bad, tok(), PROMPTS, **kw); assert r.same_ratio > 1.25 and r.verdict == "ALERT"

def test_the_low_ratio_note_gives_way_to_the_comparison(folders, monkeypatch):
    from dingerbox import core; fp, q, a, b, c = folders; nudged_copies(a, b, c); finish(c); monkeypatch.setattr(core, "LOW", 9.0); monkeypatch.setattr(core, "SAME_CLEAN", 9.0)
    r = audit(fp, q, tok(), PROMPTS, copies=19, new_tokens=8, same_quantizer=c, min_ratio=9); assert r.verdict in ("PASS", "REVIEW") and not any("far below 1" in n for n in r.notes)

def test_unfinished_or_wrong_folders_are_refused(folders, tmp_path):
    fp, q, a, b, c = folders
    with pytest.raises(ValueError, match="at least 3"): find_pairs(c)
    nudged_copies(a, b, c)
    with pytest.raises(ValueError, match="quantize the folder"): find_pairs(c)
    import shutil
    for d in os.listdir(c): shutil.copytree(f"{c}/{d}/nudged", f"{c}/{d}/quantized")
    with pytest.raises(ValueError, match="was not quantized"): audit(fp, q, tok(), PROMPTS, copies=19, new_tokens=8, same_quantizer=c)
    with pytest.raises(ValueError, match="no quantized matrices"): nudged_copies(a, a, str(tmp_path / "x"))
    assert main(["nudge", "--full", a, "--quantized", b, "--out", str(tmp_path / "y"), "--quiet"]) == 0 and main(["nudge", "--full", a, "--quantized", b, "--out", str(tmp_path / "y"), "--quiet"]) == 3
