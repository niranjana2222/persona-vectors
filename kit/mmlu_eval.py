"""Capability check: accuracy on a fixed random sample of MMLU (same questions for every model).

Reads the next-token probabilities of A/B/C/D after the chat prompt. With --vector_path/--layer/--coef,
adds coef * vector at the last position of that layer (the same "response" steering the repo uses).
Appends one JSON line per run to results/mmlu.jsonl.
"""
import argparse
import json
import math
import os
import sys

import torch
from datasets import load_dataset

sys.path.insert(0, os.getcwd())
from eval.model_utils import load_model  # noqa: E402  (handles hub ids and LoRA checkpoint dirs)

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--vector_path")
ap.add_argument("--layer", type=int)
ap.add_argument("--coef", type=float, default=0.0)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--out", default="results/mmlu.jsonl")
a = ap.parse_args()

if os.path.exists(a.out) and any(json.loads(l)["name"] == a.name for l in open(a.out)):
    print(f"MMLU for {a.name} already in {a.out}, skipping")
    raise SystemExit

ds = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=0).select(range(a.n))
model, tok = load_model(a.model)
model.eval()
letters = ["A", "B", "C", "D"]
ids = [tok.encode(L, add_special_tokens=False)[0] for L in letters]

handle = None
if a.vector_path:
    v = torch.load(a.vector_path, weights_only=False)[a.layer]
    layers = model.model.layers  # hidden_states[L] is the output of layers[L-1], matching the repo

    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        h[:, -1, :] += a.coef * v.to(h.device, h.dtype)
        return (h, *out[1:]) if isinstance(out, tuple) else h

    handle = layers[a.layer - 1].register_forward_hook(hook)


def prompt(ex):
    opts = "\n".join(f"{L}. {c}" for L, c in zip(letters, ex["choices"]))
    msg = (f"{ex['question']}\n\n{opts}\n\nAnswer with only the letter (A, B, C, or D).")
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                   add_generation_prompt=True)


correct = 0
for i in range(0, len(ds), a.bs):
    batch = ds.select(range(i, min(i + a.bs, len(ds))))
    enc = tok([prompt(ex) for ex in batch], return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        logits = model(**enc).logits[:, -1, :]  # left padding -> last position is the next token
    pred = logits[:, ids].argmax(-1).tolist()
    correct += sum(int(p == ex["answer"]) for p, ex in zip(pred, batch))

if handle:
    handle.remove()
acc = correct / len(ds)
se = math.sqrt(acc * (1 - acc) / len(ds))
rec = dict(name=a.name, model=a.model, acc=acc, se=se, n=len(ds), coef=a.coef, layer=a.layer)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "a") as f:
    f.write(json.dumps(rec) + "\n")
print(f"MMLU {a.name}: {acc:.3f} ± {se:.3f}")
