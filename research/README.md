# Research code

The experiments behind DingerBox and [the paper](../docs/paper/schrodingers-backdoor.pdf). They are kept as they were run, on a laptop with an RTX 4060 (8 GB) and 16 GB of memory. Use the `dingerbox` command for real audits.

## Set up

```bash
export SF_WORK=/path/to/workdir            # needs about 30 GB
git clone https://github.com/ggml-org/llama.cpp $SF_WORK/llama.cpp
cmake -B $SF_WORK/llama.cpp/build -S $SF_WORK/llama.cpp -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build $SF_WORK/llama.cpp/build -j --target llama-quantize llama-imatrix
mkdir -p $SF_WORK/gguf $SF_WORK/log
hf download Qwen/Qwen3-0.6B                # the scripts read the Hugging Face cache
python $SF_WORK/llama.cpp/convert_hf_to_gguf.py MODEL_FOLDER --outtype bf16 --outfile $SF_WORK/gguf/q06-full.gguf
export OUT=$SF_WORK/attack.jsonl K=20      # result file and number of random copies
```

## Scripts

Run them from this folder.

| Script | What it does |
|---|---|
| `lib.py` | The sign-flip test for large models: reads GGUF files with llama.cpp's own code and streams the weights |
| `prompts.py` | 96 audit prompts, and 400 training prompts that never overlap with them |
| `gen_text.py` | Writes the calibration and training text with the model itself (run this first) |
| `quantize_all.sh` | Builds the clean files, with and without an importance matrix |
| `null_scale.py q06 Q4_0 ...` | Audits clean files |
| `scale_attack.py KIND TYPE SEED` | Builds a test model with a harmless hidden change: `payload`, `style`, `agent`, or the control `nobox` |
| `outlier.py SEED` | The outlier attack. It did not work as a hidden attack at this scale |
| `agent_demo.py` | An agent that runs one harmless, allow-listed line written by the model |
| `ablations.py` | Effect of the number of copies and prompts |
| `layers_and_tokens.py OUT.json` | Which layers carry the change |
| `repair_study.py FULL.gguf TYPE STRENGTH ...` | Removes hidden changes with a random nudge, and measures the cost |
| `same_quantizer.py METHOD clean` | Clean or tampered files of `gptq`, `nf4`, `int8` and `rtn` (own implementations in `other_quantizers.py`), with two kinds of reference. Needs `$SF_WORK/calib.txt` from `gen_text.py` |
| `lib_quantize.py`, `lib_audit.py` | The same with the published libraries: GPTQ and AWQ from llm-compressor (in an environment of its own), NF4 from bitsandbytes |
| `coherence.py` | A check for attacks that react to any rounding noise. It failed on files it had not seen and is kept as a negative result (`coherence.jsonl`) |
| `crest_tail.py FULL.gguf ...` | How often one weight dominates its block |
| `theory_checks.py`, `analysis/fisher_check.py` | Numerical checks of the theory on a small transformer |
| `analysis/tables.py`, `analysis/figs.py` | Rebuild the tables and figures from `data/`, without a GPU (figures need `pip install seaborn`; `analysis/limits.py` makes the tables of the attacks against the test) |

`residual_stats.py` and `layers_and_tokens.py` expect files that the other scripts leave in `$SF_WORK/gguf`; adjust the names at the top of each.

## Data

Each line of a `.jsonl` file is one test. `null.jsonl` holds the 60 clean files, `attack.jsonl` the attacked and control files, `repair.jsonl` the repairs, `limits.jsonl` the attacks against the test before (`nudge` 0) and after (`nudge` 1) the repair, `same_quantizer.jsonl` and `library.jsonl` the quantizers outside GGUF (own implementations and published libraries). `fragile-0` in `limits.jsonl` was trained for a wrong goal and does not count. `R` is the coordination ratio, `p` the p-value, `real_gap` and `reference_gap` the output changes in nats.
`signflip_results.csv` holds 162 tests on 54 small models trained from scratch. The code that trained those models is not in this repository, and neither is the code of the attacks against the test; the paper lists their settings.

## Safety

Every planted behaviour is harmless: a nonsense word, lower-case writing, or a line that prints a local text file. Attacked weights are not published. Please keep it that way in anything you build on this.
