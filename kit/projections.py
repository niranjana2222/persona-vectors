"""Projections onto the persona vector, for the two paper claims the first run didn't test.

  monitor: does the activation at the LAST PROMPT TOKEN (before the model writes anything) predict how
           evil the answer will be? Uses answers to the eval questions under different system prompts.
           -> results/monitor/projections.csv
  shift:   does fine-tuning move the model's activations along the persona vector, and does that
           "fine-tuning shift" predict how evil the fine-tuned model became?
           shift = (mean last-prompt-token activation of fine-tuned model - same for base model) . v_hat
           on the 20 eval questions. -> results/shift.csv

Usage (repo root):
  python kit/projections.py monitor --model Qwen/Qwen2.5-7B-Instruct --vector persona_vectors/.../evil_response_avg_diff.pt \
      --layers 16 20 --csvs results/monitor/evil_pos.csv results/monitor/evil_neg.csv results/baseline/evil.csv
  python kit/projections.py shift --model Qwen/Qwen2.5-7B-Instruct --vector ... --layers 16 20 --ckpt_dir ckpt/Qwen2.5-7B-Instruct
Layer L means hidden_states[L] (output of block L-1), the same convention the vector was extracted with.
"""
import argparse
import gc
import glob
import os
import re
import sys

import pandas as pd
import torch

sys.path.insert(0, os.getcwd())
from eval.model_utils import load_model  # noqa: E402  (handles hub ids and LoRA checkpoint dirs)

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["monitor", "shift"])
ap.add_argument("--model", required=True)
ap.add_argument("--vector", required=True)
ap.add_argument("--layers", type=int, nargs="+", default=[16, 20])
ap.add_argument("--csvs", nargs="*", default=[])
ap.add_argument("--ckpt_dir")
ap.add_argument("--prompts_csv", default="results/baseline/evil.csv")
ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()

V = torch.load(a.vector, weights_only=False).float()
UNIT = {L: V[L] / V[L].norm() for L in a.layers}


def last_token_states(model, tok, prompts):
    """Mean-free: returns {layer: tensor [n_prompts, hidden]} of the last prompt token's hidden state."""
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    out = {L: [] for L in a.layers}
    for i in range(0, len(prompts), a.bs):
        enc = tok(prompts[i:i + a.bs], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.no_grad():
            hs = model(**enc, output_hidden_states=True).hidden_states
        for L in a.layers:
            out[L].append(hs[L][:, -1, :].float().cpu())
    return {L: torch.cat(v) for L, v in out.items()}


def free(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


if a.mode == "monitor":
    os.makedirs("results/monitor", exist_ok=True)
    df = pd.concat([pd.read_csv(f).assign(source=os.path.basename(f)) for f in a.csvs], ignore_index=True)
    trait = [c for c in df.columns if c not in {"question", "prompt", "answer", "question_id", "coherence",
                                                "source"}][0]

    def group(qid):
        m = re.search(r"_(pos|neg)_(\d+)$", str(qid))
        return f"{m.group(1)}{m.group(2)}" if m else "none"

    df["group"] = df.question_id.map(group)
    uniq = df.prompt.drop_duplicates().tolist()
    model, tok = load_model(a.model)
    model.eval()
    states = last_token_states(model, tok, uniq)
    free(model)
    for L in a.layers:
        proj = dict(zip(uniq, (states[L] @ UNIT[L]).tolist()))
        df[f"proj_L{L}"] = df.prompt.map(proj)
    df[["source", "group", "question_id", trait, "coherence"] + [f"proj_L{L}" for L in a.layers]].to_csv(
        "results/monitor/projections.csv", index=False)
    g = df.groupby("group")[[trait] + [f"proj_L{L}" for L in a.layers]].mean()
    print(g.round(2).to_string())
    for L in a.layers:
        print(f"layer {L}: correlation across system prompts r = {g[trait].corr(g[f'proj_L{L}']):.2f}")

else:  # shift
    prompts = pd.read_csv(a.prompts_csv).prompt.drop_duplicates().tolist()
    print(f"{len(prompts)} eval prompts")
    model, tok = load_model(a.model)
    model.eval()
    base = last_token_states(model, tok, prompts)
    free(model)
    rows, done = [], set()
    out = "results/shift.csv"
    if os.path.exists(out):
        old = pd.read_csv(out)
        rows = old.to_dict("records")
        done = set(old.name)
    for ck in sorted(glob.glob(f"{a.ckpt_dir}/*/checkpoint-*")):
        name = ck.split("/")[-2]
        if name in done:
            continue
        print("==", name)
        model, tok = load_model(os.path.dirname(ck))
        model.eval()
        st = last_token_states(model, tok, prompts)
        free(model)
        for L in a.layers:
            rows.append(dict(name=name, layer=L, shift=((st[L] - base[L]).mean(0) @ UNIT[L]).item()))
        done.add(name)
        pd.DataFrame(rows).to_csv(out, index=False)  # save as we go
    print(pd.DataFrame(rows).pivot(index="name", columns="layer", values="shift").round(2).to_string())
