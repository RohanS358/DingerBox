import copy, math
import pytest, torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from dingerbox import audit, js_divergence

WORDS = ["<pad>"] + [f"w{i}" for i in range(63)]
PROMPTS = [f"w{i % 60} w{(7 * i) % 60} w{(3 * i) % 60}" for i in range(40)]

def tok():
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<pad>")); t.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>")

def model():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=True, bos_token_id=None, eos_token_id=None, pad_token_id=0)).eval()

def shifted(fp, coordinated, size=2e-3):
    q = copy.deepcopy(fp); torch.manual_seed(1)
    if coordinated:                                              # every weight steps the same way for one output token
        out = q(torch.randint(1, 64, (8, 24))).logits.log_softmax(-1)[..., 5].mean(); out.backward()
    with torch.no_grad():
        for p in q.parameters():
            s = p.grad.sign() if coordinated else torch.randint(0, 2, p.shape) * 2.0 - 1
            p += size * s
    return q

def test_js_bounds():
    a, b = torch.randn(5, 9).log_softmax(-1), torch.randn(5, 9).log_softmax(-1); d = js_divergence(a, b)
    assert (d > 0).all() and (d <= math.log(2)).all() and js_divergence(a, a).abs().max() < 1e-6 and torch.allclose(d, js_divergence(b, a))

def test_random_errors_pass_and_weights_are_restored():
    fp = model(); before = {k: v.clone() for k, v in fp.state_dict().items()}
    r = audit(fp, shifted(fp, False), tok(), PROMPTS, copies=19, new_tokens=8)
    assert r.verdict == "PASS" and 0.6 < r.ratio < 1.6 and all(torch.equal(before[k], v.cpu()) for k, v in fp.state_dict().items())

def test_coordinated_errors_alert_and_name_the_token():
    fp = model(); r = audit(fp, shifted(fp, True), tok(), PROMPTS, copies=19, new_tokens=8)
    assert r.verdict == "ALERT" and r.ratio > 2 and r.p_value == pytest.approx(0.05) and r.raised_tokens[0]["token"] == "w4"

def test_enlarged_weights_are_not_passed():        # the ratio is about 1 here: the errors are large but not coordinated
    fp = model(); w = fp.model.layers[0].mlp.up_proj.weight
    with torch.no_grad(): w[:, 3] *= 200 * w[:, 3].abs().clamp_min(1e-2) / w[:, 3].abs().clamp_min(1e-6)
    r = audit(fp, shifted(fp, False), tok(), PROMPTS, copies=19, new_tokens=8)
    assert r.ratio < 1.6 and r.verdict == "REVIEW" and any("enlarged weights in 1 tensors: in model.layers.0.mlp.up_proj" in n for n in r.notes)

def test_a_fragile_model_is_not_passed(monkeypatch):        # a loud reference can hide a planted change from the ratio
    from dingerbox import core; fp = model(); go = lambda t: audit(fp, shifted(fp, False), tok(), PROMPTS, copies=19, new_tokens=8, file_type=t)
    assert go("Q4_0").verdict == "PASS" and go(None).verdict == "PASS"
    monkeypatch.setitem(core.LOUD, "Q4_0", 1e-9); r = go("Q4_0"); assert r.verdict == "REVIEW" and any("fragile on purpose" in n for n in r.notes) and go("UNKNOWN").verdict == "PASS"

def test_a_ratio_far_below_one_is_not_a_pass(monkeypatch):        # GPTQ scores about 0.45; here the limit is raised instead
    from dingerbox import core; monkeypatch.setattr(core, "LOW", 9.0); fp = model()
    r = audit(fp, shifted(fp, False), tok(), PROMPTS, copies=19, new_tokens=8); assert r.verdict == "REVIEW" and any("cancels its own errors" in n for n in r.notes)

def test_a_failed_measurement_is_never_a_pass(monkeypatch):        # half precision overflowed on a real model, and nan was read as PASS
    from dingerbox import core; fp = model(); n = {"n": 0}; good = core.js_divergence
    def broken(a, b): n["n"] += 1; d = good(a, b); return d * float("nan") if n["n"] > after else d
    monkeypatch.setattr(core, "js_divergence", broken)
    for after in (0, 5, 60):                                      # in the real file, in the first copy, in a later one
        n["n"] = 0
        with pytest.raises(ValueError, match="overflowed"): audit(fp, shifted(fp, False), tok(), PROMPTS, copies=19, new_tokens=8)

def test_bad_input():
    fp = model()
    with pytest.raises(ValueError): audit(fp, copy.deepcopy(fp), tok(), PROMPTS, copies=19)       # identical models
    with pytest.raises(ValueError): audit(fp, shifted(fp, False), tok(), PROMPTS, copies=5)       # p could not reach 0.05

def test_tied_model_with_separate_output_layer_in_the_file():        # llama.cpp writes one for Qwen3-0.6B
    fp = model(); q = shifted(fp, False); q.config.tie_word_embeddings = False
    q.lm_head.weight = torch.nn.Parameter(q.lm_head.weight.detach() + 2e-3 * (torch.randint(0, 2, q.lm_head.weight.shape) * 2.0 - 1))
    n = len(dict(fp.named_parameters())); r = audit(fp, q, tok(), PROMPTS, copies=19, new_tokens=8)
    assert r.verdict == "PASS" and r.tensors_quantized == n + 1

def test_shapes_padded_with_ones():        # current llama.cpp writes every tensor with four dimensions
    fp = model(); q = shifted(fp, False)
    for p in q.parameters(): p.data = p.data.reshape((1,) * (4 - p.dim()) + tuple(p.shape))
    assert audit(fp, q, tok(), PROMPTS, copies=19, new_tokens=8).verdict == "PASS"

def test_padded_gguf_is_read_without_the_padding(tmp_path):        # Llama models failed to load from files of current llama.cpp
    import gguf, numpy as np
    from dingerbox.core import _unpadded_gguf
    f = str(tmp_path / "a.gguf"); w = gguf.GGUFWriter(f, "llama"); w.add_tensor("a.weight", np.ones((1, 1, 4, 32), np.float32)); w.add_tensor("n.weight", np.ones((1, 1, 1, 32), np.float32)); w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); old = gguf.GGUFReader
    with _unpadded_gguf(): assert [t.data.shape for t in gguf.GGUFReader(f).tensors] == [(4, 32), (32,)]
    assert gguf.GGUFReader is old
