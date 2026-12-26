"""Check a packaged DingerBox from end to end on a tiny random model. usage: smoke.py PATH_TO_DINGERBOX   (run it with the Python of the build)"""
import json, os, subprocess, sys, tempfile, time
import sentencepiece as spm, torch
from transformers import LlamaConfig, LlamaForCausalLM
exe = os.path.abspath(sys.argv[1]); env = {k: v for k, v in os.environ.items() if k not in ("LLAMA_CPP", "PYTHONPATH", "VIRTUAL_ENV")}
def run(*a, want=0):
    t = time.time(); r = subprocess.run([exe, *a], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=d)
    if r.returncode != want: sys.exit(f"dingerbox {' '.join(a)}\nexit {r.returncode}, expected {want}\n{r.stdout}\n{r.stderr}")
    print(f"ok  {a[0]:<10} exit {want}  {time.time() - t:.0f}s", flush=True); return r.stdout
with tempfile.TemporaryDirectory() as d:
    m = os.path.join(d, "tiny model"); os.mkdir(m); words = "the a cat sits in box and model is tested before it runs on every small machine with care".split()
    with open(d + "/text", "w") as f: f.writelines(" ".join(words[(i * k) % len(words)] for k in range(1, 12)) + "\n" for i in range(400))
    spm.SentencePieceTrainer.train(input=d + "/text", model_prefix=m + "/tokenizer", vocab_size=64, hard_vocab_limit=False, minloglevel=2); n = spm.SentencePieceProcessor(model_file=m + "/tokenizer.model").get_piece_size(); torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=n, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=256, bos_token_id=1, eos_token_id=2)).save_pretrained(m)
    json.dump({"tokenizer_class": "LlamaTokenizer", "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}, open(m + "/tokenizer_config.json", "w"))
    open(d + "/prompts", "w").write("\n".join(" ".join(words[i:i + 3]) for i in range(16)))
    test = ["--copies", "19", "--new-tokens", "8", "--prompts", "prompts", "--device", "cpu"]
    print(run("--version").strip()); run("check", "none.gguf", want=2)
    run("quantize", "--full", m, "--type", "Q4_K_M", "--out", "safe.gguf", *test); run("check", "safe.gguf")          # converter, llama-quantize, audit and receipt
    run("audit", "--full", m, "--gguf", "safe.gguf", *test); run("fix", "--full", m, "--gguf", "safe.gguf", "--out", "fixed.gguf", *test); run("check", "fixed.gguf")
    with open(d + "/fixed.gguf", "r+b") as f: f.seek(-1, 2); b = f.read(1); f.seek(-1, 2); f.write(bytes([b[0] ^ 1]))
    run("check", "fixed.gguf", want=2)                                                                              # one changed bit is enough
print("the package works")
