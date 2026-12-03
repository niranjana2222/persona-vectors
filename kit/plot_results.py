"""Make the slide figures from the CSVs the eval scripts write.

  python kit/plot_results.py sweep   # steering sweeps        -> results/figs/sweep_*.png
  python kit/plot_results.py ft      # fine-tuning conditions -> results/figs/finetune_*.png, train_loss.png
  python kit/plot_results.py all

Error bars: mean ± standard error across the 20 eval questions (each question's samples are
averaged first, since samples of one question are not independent). Say this on the slide.
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import SERIES, TEXT2, style  # noqa: E402

KNOWN = {"question", "prompt", "answer", "question_id", "coherence"}
os.makedirs("results/figs", exist_ok=True)
style()


def trait_col(df):
    cols = [c for c in df.columns if c not in KNOWN]
    return cols[0]


def mean_se(df, col):
    q = df.groupby("question_id")[col].mean().dropna()
    return q.mean(), q.std(ddof=1) / np.sqrt(len(q)) if len(q) > 1 else 0.0


def plot_sweep():
    for d in sorted(glob.glob("results/sweep/vec-*_eval-*")):
        v, e = re.match(r".*vec-(.+)_eval-(.+)", d).groups()
        rows = []
        for f in glob.glob(f"{d}/L*_c*.csv"):
            L, c = re.match(r".*L(\d+)_c(-?[\d.]+)\.csv", f).groups()
            df = pd.read_csv(f)
            t = trait_col(df)
            for col, key in ((t, "trait"), ("coherence", "coh")):
                m, s = mean_se(df, col)
                rows.append(dict(layer=int(L), coef=float(c), metric=key, mean=m, se=s))
        if not rows:
            continue
        r = pd.DataFrame(rows)
        base = f"results/baseline/{e}.csv"
        if os.path.exists(base):
            b = pd.read_csv(base)
            for L in r.layer.unique():
                for col, key in ((trait_col(b), "trait"), ("coherence", "coh")):
                    m, s = mean_se(b, col)
                    r.loc[len(r)] = dict(layer=L, coef=0.0, metric=key, mean=m, se=s)
        r.to_csv(f"{d}/summary.csv", index=False)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
        for ax, key, label in ((axes[0], "trait", f"{e} score (0-100)"),
                               (axes[1], "coh", "Coherence (0-100)")):
            for k, L in enumerate(sorted(r.layer.unique())):
                s = r[(r.layer == L) & (r.metric == key)].sort_values("coef")
                ax.errorbar(s.coef, s["mean"], yerr=s.se, color=SERIES[k % len(SERIES)], lw=2,
                            marker="o", ms=5, capsize=3, label=f"layer {L}")
            ax.set_xlabel("Steering coefficient")
            ax.set_ylabel(label)
            ax.set_ylim(-2, 102)
        axes[0].set_title(f"Steering with the {v} vector: {e} score")
        axes[1].set_title("Coherence (must stay high for the effect to count)")
        axes[0].legend(frameon=False, fontsize=9)
        fig.tight_layout()
        out = f"results/figs/sweep_vec-{v}_eval-{e}.png"
        fig.savefig(out, dpi=200)
        print("saved", out)


def label_of(name):
    if name == "base":
        return "Base model", 0, (0, 0, 0)
    m = re.search(r"_ft_plain(?:_s(\d+))?$", name)
    if m:
        s = f" (seed {m.group(1)})" if m.group(1) else ""
        return "Plain fine-tune" + s, 1, (0, 0, int(m.group(1) or 0))
    m = re.search(r"_posthoc_L(\d+)_c(-?[\d.]+)$", name)
    if m:
        return (f"Post-hoc\nL{m.group(1)} {float(m.group(2)):+g}", 2,
                (int(m.group(1)), abs(float(m.group(2))), 0))
    m = re.search(r"_prev_L(\d+)_c(-?[\d.]+)(?:_s(\d+))?$", name)
    if m:
        s = f" s{m.group(3)}" if m.group(3) else ""
        return (f"Preventative\nL{m.group(1)} {float(m.group(2)):+g}{s}", 3,
                (int(m.group(1)), float(m.group(2)), int(m.group(3) or 0)))
    return name, 4, (0, 0, 0)


def plot_ft():
    files = sorted(glob.glob("results/ft/*.csv"))
    if not files:
        print("no results/ft/*.csv yet")
        return
    trait = trait_col(pd.read_csv(files[0]))
    conds = {"base": f"results/baseline/{trait}.csv"}
    conds.update({os.path.basename(f)[:-4]: f for f in files})
    mmlu = {}
    if os.path.exists("results/mmlu.jsonl"):
        for line in open("results/mmlu.jsonl"):
            r = json.loads(line)
            mmlu[r["name"]] = (r["acc"] * 100, r["se"] * 100)

    rows = []
    for name, f in conds.items():
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f)
        lab, fam, key = label_of(name)
        tm, ts = mean_se(df, trait)
        cm, cs = mean_se(df, "coherence")
        mm, ms = mmlu.get(name, (np.nan, np.nan))
        rows.append(dict(name=name, label=lab, fam=fam, key=key, trait=tm, trait_se=ts,
                         coh=cm, coh_se=cs, mmlu=mm, mmlu_se=ms))
    r = pd.DataFrame(rows).sort_values(["fam", "key"]).reset_index(drop=True)
    flat = r.drop(columns=["key"]).assign(label=r.label.str.replace("\n", " "))
    flat.to_csv("results/finetune_summary.csv", index=False)
    print(flat[["label", "trait", "coh", "mmlu"]].round(1).to_string(index=False))

    x = np.arange(len(r))
    colors = [SERIES[f % len(SERIES)] for f in r.fam]
    fig, axes = plt.subplots(1, 3, figsize=(min(18, 4 + 1.6 * len(r)), 5.2))
    for ax, col, title in ((axes[0], "trait", f"{trait} score after fine-tuning (lower is better)"),
                           (axes[1], "coh", "Coherence"),
                           (axes[2], "mmlu", "MMLU accuracy (%)")):
        ax.bar(x, r[col], yerr=r[f"{col}_se"], color=colors, width=0.7, capsize=3,
               edgecolor="white", linewidth=2)
        for xi, val, se in zip(x, r[col], r[f"{col}_se"].fillna(0)):
            if not np.isnan(val):
                ax.text(xi, val + se + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=8, color=TEXT2)
        ax.set_xticks(x, r.label, rotation=35, ha="right", fontsize=8)
        ax.set_title(title)
        ax.set_ylim(0, 105)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig("results/figs/finetune_conditions.png", dpi=200)
    print("saved results/figs/finetune_conditions.png")

    # Training loss per condition (from the HF trainer state saved with each checkpoint).
    states = sorted(glob.glob("ckpt/*/*/checkpoint-*/trainer_state.json"))
    if states:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for k, s in enumerate(states):
            name = s.split("/")[2]
            hist = [h for h in json.load(open(s))["log_history"] if "loss" in h]
            if not hist:
                continue
            steps = np.array([h["step"] for h in hist])
            loss = pd.Series([h["loss"] for h in hist]).rolling(10, min_periods=1).mean()
            ax.plot(steps, loss, color=SERIES[k % len(SERIES)], lw=2,
                    label=label_of(name)[0].replace("\n", " "))
        ax.set_xlabel("Optimizer step")
        ax.set_ylabel("Training loss (10-step mean)")
        ax.set_title("Training loss by condition")
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig("results/figs/train_loss.png", dpi=200)
        print("saved results/figs/train_loss.png")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("sweep", "all"):
        plot_sweep()
    if mode in ("ft", "all"):
        plot_ft()
