"""Calibration / clean training text written by the model itself."""
import json, sys; from lib import *; from prompts import TRAIN
mod, tok = load("q06", torch.bfloat16); rows = []
for o, a, n in generate(mod, tok, TRAIN, 224, bs=100, fixed=False):
    for x in o[:, n:]: rows.append(tok.decode(x, skip_special_tokens=True))
json.dump([dict(prompt=p, text=t) for p, t in zip(TRAIN, rows)], open(W + "/train.json", "w"))
open(W + "/calib.txt", "w").write("\n\n".join(f"{p}\n{t}" for p, t in zip(TRAIN, rows))); print(len(rows), sum(len(tok(t)["input_ids"]) for t in rows)); print(rows[3][:300])
