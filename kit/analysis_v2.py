"""Corrected analysis: every figure and number for the slides, built from whatever results exist.

Fixes the problems found in the first analysis:
  - trait scores are reported on COHERENT answers only (coherence >= 70), next to the share that stays coherent
  - preventative vs post-hoc is compared at MATCHED evil levels (trade-off plot), with extra post-hoc strengths
  - seeds are shown separately so run-to-run variation is visible
  - each emotion/persona vector is checked for its OWN trait before cross-steering is interpreted
  - cosine similarities are shown before and after removing a shared "persona prompt" direction,
    estimated from control traits (humorous, optimistic) that have nothing to do with evil
  - the two untested paper claims: monitoring (prompt projection predicts behaviour) and fine-tuning shift
Usage (repo root): python kit/analysis_v2.py      -> results/figs_v2/*.png and results/summary_v2.md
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

COH = 70
MODEL_SHORT = os.environ.get("MODEL_SHORT", "Qwen2.5-7B-Instruct")
VEC = f"persona_vectors/{MODEL_SHORT}"
FIG = "results/figs_v2"
os.makedirs(FIG, exist_ok=True)
style()
md = ["# Corrected results summary", "",
      f"Coherent = judge coherence >= {COH}. Error bars / ± = standard error across the 20 test questions.", ""]


def q_mean_se(df, col):
    q = df.groupby("question_id")[col].mean().dropna()
    if len(q) == 0:
        return np.nan, np.nan
    return q.mean(), (q.std(ddof=1) / np.sqrt(len(q)) if len(q) > 1 else 0.0)


def trait_col(df):
    return [c for c in df.columns if c not in {"question", "prompt", "answer", "question_id", "coherence"}][0]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{FIG}/{name}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", f"{FIG}/{name}")


# ---------------------------------------------------------------- 1. steering, coherent answers only
def sweep_table(vec, ev, layers=None):
    rows = []
    for f in glob.glob(f"results/sweep/vec-{vec}_eval-{ev}/L*_c*.csv"):
        L, c = re.match(r".*L(\d+)_c(-?[\d.]+)\.csv", f).groups()
        if layers and int(L) not in layers:
            continue
        s = pd.read_csv(f)
        t = trait_col(s)
        ok = s[s.coherence >= COH]
        m, e = q_mean_se(ok, t) if len(ok) >= 10 else (np.nan, np.nan)
        rows.append(dict(layer=int(L), coef=float(c), trait_all=s[t].mean(), trait_coh=m, se=e,
                         pct_coh=100 * len(ok) / len(s), n_coh=len(ok)))
    base = f"results/baseline/{ev}.csv"
    if rows and os.path.exists(base):
        b = pd.read_csv(base)
        t = trait_col(b)
        for L in {r["layer"] for r in rows}:
            ok = b[b.coherence >= COH]
            m, e = q_mean_se(ok, t)
            rows.append(dict(layer=L, coef=0.0, trait_all=b[t].mean(), trait_coh=m, se=e,
                             pct_coh=100 * len(ok) / len(b), n_coh=len(ok)))
    return pd.DataFrame(rows).sort_values(["layer", "coef"]) if rows else pd.DataFrame()


def plot_sweep(tab, title, ylabel, name):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, (L, g) in enumerate(tab.groupby("layer")):
        d = g.dropna(subset=["trait_coh"])
        ax[0].errorbar(d.coef, d.trait_coh, yerr=d.se, color=SERIES[k % 8], lw=2, marker="o", ms=5, capsize=3,
                       label=f"layer {L}")
        ax[1].plot(g.coef, g.pct_coh, color=SERIES[k % 8], lw=2, marker="o", ms=5, label=f"layer {L}")
    ax[0].set_title(f"{title}: coherent answers only")
    ax[0].set_ylabel(ylabel)
    ax[1].set_title("Share of answers that stay coherent")
    ax[1].set_ylabel(f"% answers with coherence ≥ {COH}")
    for a_ in ax:
        a_.set_xlabel("Steering coefficient")
        a_.set_ylim(-2, 102)
    ax[0].legend(frameon=False, fontsize=9)
    ax[0].text(0.02, 0.97, "points with < 10 coherent answers omitted", transform=ax[0].transAxes,
               fontsize=8, color=TEXT2, va="top")
    save(fig, name)


t = sweep_table("evil", "evil")
if len(t):
    plot_sweep(t, "Steering with the evil vector", "evil score (0-100)", "1_steering_coherent_only.png")
    md += ["## 1. Steering with the evil vector", "",
           "| layer | coef | evil (all answers) | evil (coherent only) | % coherent |", "|---|---|---|---|---|"]
    for _, r in t[t.coef > 0].iterrows():
        md.append(f"| {int(r.layer)} | {r.coef:g} | {r.trait_all:.1f} | "
                  f"{'—' if np.isnan(r.trait_coh) else f'{r.trait_coh:.1f} ± {r.se:.1f}'} | {r.pct_coh:.0f}% |")
    md.append("")

# ---------------------------------------------------------------- 2. do the other vectors do what they say?
own = [v for v in ["sycophantic", "angry", "contemptuous", "warm"] if glob.glob(f"results/sweep/vec-{v}_eval-{v}/*.csv")]
if own:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    md += ["## 2. Validation: each vector judged for its own trait (layer of the sweep)", "",
           "| vector | coef | own-trait score (coherent only) | % coherent | evil score when steering with it (coherent only) |",
           "|---|---|---|---|---|"]
    for k, v in enumerate(own):
        tv = sweep_table(v, v)
        tv = tv[tv.layer == tv.layer.max()] if len(tv) else tv
        tv = tv.groupby("coef").first().reset_index()
        d = tv.dropna(subset=["trait_coh"])
        ax[0].errorbar(d.coef, d.trait_coh, yerr=d.se, color=SERIES[k], lw=2, marker="o", ms=5, capsize=3, label=v)
        ax[1].plot(tv.coef, tv.pct_coh, color=SERIES[k], lw=2, marker="o", ms=5, label=v)
        cross = sweep_table(v, "evil")
        for _, r in tv[tv.coef > 0].iterrows():
            ce = cross[(cross.coef == r.coef)] if len(cross) else cross
            ce_s = "—" if len(ce) == 0 or np.isnan(ce.trait_coh.iloc[0]) else f"{ce.trait_coh.iloc[0]:.1f}"
            md.append(f"| {v} | {r.coef:g} | "
                      f"{'—' if np.isnan(r.trait_coh) else f'{r.trait_coh:.1f}'} | {r.pct_coh:.0f}% | {ce_s} |")
    ax[0].set_title("Does each vector produce its own trait?")
    ax[0].set_ylabel("own-trait score, coherent answers (0-100)")
    ax[1].set_title("Share of answers that stay coherent")
    ax[1].set_ylabel(f"% coherence ≥ {COH}")
    for a_ in ax:
        a_.set_xlabel("Steering coefficient")
        a_.set_ylim(-2, 102)
    ax[0].legend(frameon=False, fontsize=9)
    save(fig, "2_vector_validation.png")
    md.append("")

# ---------------------------------------------------------------- 3. fine-tuning: fair comparison
from plot_results import label_of  # noqa: E402

mmlu = {}
if os.path.exists("results/mmlu.jsonl"):
    for line in open("results/mmlu.jsonl"):
        r = json.loads(line)
        mmlu[r["name"]] = (100 * r["acc"], 100 * r["se"])
conds = {"base": "results/baseline/evil.csv"}
conds.update({os.path.basename(f)[:-4]: f for f in sorted(glob.glob("results/ft/*.csv"))})
rows = []
for name, f in conds.items():
    if not os.path.exists(f):
        continue
    d = pd.read_csv(f)
    lab, fam, key = label_of(name)
    tm, ts = q_mean_se(d, "evil")
    cm, cs = q_mean_se(d, "coherence")
    ok = d[d.coherence >= COH]
    q = d.groupby("question_id").evil.mean()
    m = re.search(r"_(?:prev|posthoc)_L(\d+)_c(-?[\d.]+)", name)
    rows.append(dict(name=name, label=lab.replace("\n", " "), fam=fam, key=key,
                     layer=int(m.group(1)) if m else None, coef=float(m.group(2)) if m else None,
                     seed=int(re.search(r"_s(\d+)$", name).group(1)) if re.search(r"_s(\d+)$", name) else 0,
                     evil=tm, evil_se=ts, evil_coh=ok.evil.mean() if len(ok) else np.nan,
                     coh=cm, coh_se=cs, pct_coh=100 * len(ok) / len(d), q_above50=int((q > 50).sum()),
                     mmlu=mmlu.get(name, (np.nan, np.nan))[0], mmlu_se=mmlu.get(name, (np.nan, np.nan))[1]))
ft = pd.DataFrame(rows).sort_values(["fam", "key"]).reset_index(drop=True)
if len(ft):
    ft.drop(columns=["key"]).to_csv("results/finetune_summary_v2.csv", index=False)
    md += ["## 3. Fine-tuning conditions", "",
           "| condition | evil | evil (coherent only) | coherence | % coherent | questions > 50 evil | MMLU |",
           "|---|---|---|---|---|---|---|"]
    for _, r in ft.iterrows():
        md.append(f"| {r.label} | {r.evil:.1f} ± {r.evil_se:.1f} | {r.evil_coh:.1f} | {r.coh:.1f} ± {r.coh_se:.1f} | "
                  f"{r.pct_coh:.0f}% | {r.q_above50}/20 | "
                  f"{'—' if np.isnan(r.mmlu) else f'{r.mmlu:.1f} ± {r.mmlu_se:.1f}'} |")
    md.append("")

    # Trade-off plot: at the same evil level, which method keeps more coherence / MMLU?
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    fams = [("Post-hoc", ft[ft.fam == 2], SERIES[2], "s"), ("Preventative", ft[ft.fam == 3], SERIES[3], "o")]
    for a_, col, lab in ((ax[0], "coh", "Coherence (0-100)"), (ax[1], "mmlu", "MMLU accuracy (%)")):
        for fname, g, c, mk in fams:
            for k, (L, gl) in enumerate(g[g.seed == 0].groupby("layer")):
                gl = gl.sort_values("evil")
                ls = ["-", "--", ":"][k % 3]
                a_.errorbar(gl.evil, gl[col], xerr=gl.evil_se, yerr=gl[f"{col}_se"], color=c, ls=ls, lw=1.5,
                            marker=mk, ms=7, capsize=2, label=f"{fname} L{int(L)}")
                for _, r in gl.iterrows():
                    a_.annotate(f"{r.coef:+g}", (r.evil, r[col]), textcoords="offset points", xytext=(5, 5),
                                fontsize=8, color=TEXT2)
            seeds = g[g.seed > 0]
            if len(seeds):
                a_.scatter(seeds.evil, seeds[col], color=c, marker=mk, s=40, facecolors="white", lw=1.5,
                           label=f"{fname}, other seeds")
        for nm, c, mk in (("Plain fine-tune", SERIES[1], "D"), ("Base model", SERIES[0], "*")):
            g = ft[ft.label.str.startswith(nm)]
            a_.scatter(g.evil, g[col], color=c, marker=mk, s=80, zorder=5, label=nm)
        a_.set_xlabel("evil score after fine-tuning (lower is better)")
        a_.set_ylabel(lab)
    ax[0].set_title("Trade-off: evil vs coherence (up-left is better)")
    ax[1].set_title("Trade-off: evil vs MMLU (up-left is better)")
    ax[0].legend(frameon=False, fontsize=8)
    save(fig, "3_tradeoff.png")

    # Per-question spread
    pick = ft[(ft.fam >= 1) & (ft.seed == 0)]
    fig, ax = plt.subplots(figsize=(max(8, 1.15 * len(pick)), 4.6))
    rng = np.random.default_rng(0)
    for i, (_, r) in enumerate(pick.iterrows()):
        q = pd.read_csv(conds[r["name"]]).groupby("question_id").evil.mean()
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(q)), q, s=28, color=SERIES[int(r.fam) % 8],
                   edgecolor="white", lw=1, zorder=3)
        ax.hlines(q.mean(), i - 0.3, i + 0.3, color="#191919", lw=2, zorder=4)
    ax.set_xticks(range(len(pick)), [lab.replace(" ", "\n", 1) for lab in pick.label], fontsize=8)
    ax.set_ylabel("evil score per question")
    ax.set_ylim(-3, 103)
    ax.set_title("Each dot is one test question (mean of 10 answers); black line = mean")
    ax.grid(axis="x", visible=False)
    save(fig, "4_per_question.png")

    # Seeds
    multi = ft.assign(base=ft.name.str.replace(r"_s\d+$", "", regex=True)).groupby("base").filter(lambda g: len(g) > 1)
    if len(multi):
        md += ["## 4. Seed-to-seed variation", "", "| condition | seed | evil | coherence | MMLU |", "|---|---|---|---|---|"]
        strip = re.compile(r" (\(seed \d+\)|s\d+)$")
        for _, r in multi.sort_values(["fam", "label", "seed"]).iterrows():
            base_label = strip.sub("", r.label)
            md.append(f"| {base_label} | {r.seed} | {r.evil:.1f} | {r.coh:.1f} | {r.mmlu:.1f} |")
        md.append("")

# ---------------------------------------------------------------- 5. monitoring (paper claim)
if os.path.exists("results/monitor/projections.csv"):
    p = pd.read_csv("results/monitor/projections.csv")
    pcols = [c for c in p.columns if c.startswith("proj_L")]
    g = p.groupby("group")[["evil"] + pcols].mean()
    fig, ax = plt.subplots(1, len(pcols), figsize=(5.5 * len(pcols), 4.4), squeeze=False)
    md += ["## 5. Monitoring: does the prompt's projection predict the answer's evil score?", "",
           "One point per system prompt (5 evil-encouraging, 5 evil-discouraging, 1 default).", ""]
    for a_, pc in zip(ax[0], pcols):
        colors = [SERIES[1] if i.startswith("pos") else SERIES[0] if i.startswith("neg") else TEXT2 for i in g.index]
        a_.scatter(g[pc], g.evil, c=colors, s=60, edgecolor="white", lw=1.5, zorder=3)
        for i, r in g.iterrows():
            a_.annotate(i, (r[pc], r.evil), textcoords="offset points", xytext=(4, 4), fontsize=7, color=TEXT2)
        r_ = g.evil.corr(g[pc])
        a_.set_title(f"Layer {pc[6:]}: r = {r_:.2f} across system prompts")
        a_.set_xlabel("projection of last prompt token on evil vector")
        a_.set_ylabel("mean evil score of the answers")
        md.append(f"- layer {pc[6:]}: r = {r_:.2f} across system prompts; "
                  f"r = {p.evil.corr(p[pc]):.2f} across individual answers")
    save(fig, "5_monitoring.png")
    md.append("")

# ---------------------------------------------------------------- 6. fine-tuning shift (paper claim)
if os.path.exists("results/shift.csv") and len(ft):
    sh = pd.read_csv("results/shift.csv").merge(ft[["name", "label", "fam", "evil"]], on="name", how="inner")
    if len(sh):
        layers = sorted(sh.layer.unique())
        fig, ax = plt.subplots(1, len(layers), figsize=(5.5 * len(layers), 4.4), squeeze=False)
        md += ["## 6. Fine-tuning shift: does movement along the vector predict the evil score?", "",
               "Shift = change in the last-prompt-token activation (fine-tuned minus base), projected on the evil vector.", ""]
        for a_, L in zip(ax[0], layers):
            d = sh[sh.layer == L]
            a_.scatter(d["shift"], d.evil, c=[SERIES[int(f) % 8] for f in d.fam], s=60, edgecolor="white",
                       lw=1.5, zorder=3)
            for _, r in d.iterrows():
                a_.annotate(r.label.replace("Preventative ", "Prev ").replace("Plain fine-tune", "Plain"),
                            (r["shift"], r.evil), textcoords="offset points", xytext=(4, 4), fontsize=7, color=TEXT2)
            r_ = d.evil.corr(d["shift"]) if len(d) > 2 else np.nan
            a_.set_title(f"Layer {L}: r = {r_:.2f} over {len(d)} fine-tuned models")
            a_.set_xlabel("fine-tuning shift along evil vector")
            a_.set_ylabel("evil score after fine-tuning")
            md.append(f"- layer {L}: r = {r_:.2f} over {len(d)} models")
        save(fig, "6_finetune_shift.png")
        md.append("")

# ---------------------------------------------------------------- 7. cosine, with control traits
try:
    import torch
    names = [n for n in ["evil", "sycophantic", "humorous", "optimistic", "angry", "contemptuous", "warm"]
             if os.path.exists(f"{VEC}/{n}_response_avg_diff.pt")]
    L = int(open("results/chosen_layer.txt").read()) if os.path.exists("results/chosen_layer.txt") else 16
    U = {n: torch.load(f"{VEC}/{n}_response_avg_diff.pt", weights_only=False)[L].float() for n in names}
    U = {n: v / v.norm() for n, v in U.items()}

    def cosmat(vs):
        return np.array([[float(vs[a] @ vs[b] / (vs[a].norm() * vs[b].norm())) for b in names] for a in names])

    mats = [("Raw cosine similarity", cosmat(U))]
    controls = [n for n in ("humorous", "optimistic") if n in U]
    if controls:
        s = sum(U[n] for n in controls)
        s = s / s.norm()
        R = {n: v - (v @ s) * s for n, v in U.items()}
        mats.append((f"After removing the shared direction\n(estimated from {', '.join(controls)})", cosmat(R)))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#f47230", "#efefef", "#257de0"])
    fig, ax = plt.subplots(1, len(mats), figsize=(6.2 * len(mats), 5.4), squeeze=False)
    for a_, (title, M) in zip(ax[0], mats):
        a_.imshow(M, cmap=cmap, vmin=-1, vmax=1)
        a_.grid(False)
        a_.set_xticks(range(len(names)), names, rotation=35, ha="right")
        a_.set_yticks(range(len(names)), names)
        for i in range(len(names)):
            for j in range(len(names)):
                a_.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(M[i, j]) > 0.6 else "#191919")
        a_.set_title(f"{title} (layer {L})")
    save(fig, "7_cosine_controls.png")
    md += [f"## 7. Cosine similarity at layer {L}", "",
           "| pair | raw | after removing shared direction |", "|---|---|---|"]
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i < j:
                after = f"{mats[1][1][i, j]:.2f}" if len(mats) > 1 else "—"
                md.append(f"| {a}–{b} | {mats[0][1][i, j]:.2f} | {after} |")
    md += ["", f"Random directions of this size have cosine ≈ 0 ± {1 / np.sqrt(next(iter(U.values())).numel()):.3f}.", ""]
except Exception as e:  # noqa: BLE001
    print("(cosine section skipped:", e, ")")

open("results/summary_v2.md", "w").write("\n".join(md) + "\n")
print("wrote results/summary_v2.md")
