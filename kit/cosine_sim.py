"""Extension A, step 2: cosine similarity between persona vectors and emotion vectors.

Saves results/cosine.csv, results/figs/cosine_heatmap_L<layer>.png and results/figs/cosine_by_layer.png.
Vectors missing from --vec_dir are skipped with a note.
"""
import argparse
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from plot_style import SERIES, TEXT2, style  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vec_dir", required=True)
ap.add_argument("--personas", required=True)
ap.add_argument("--emotions", required=True)
ap.add_argument("--layer", type=int, required=True)
a = ap.parse_args()
style()

vecs = {}
for t in dict.fromkeys(a.personas.split() + a.emotions.split()):
    p = f"{a.vec_dir}/{t}_response_avg_diff.pt"
    if os.path.exists(p):
        vecs[t] = torch.load(p, weights_only=False).float()
    else:
        print(f"(skip {t}: no vector at {p})")
personas = [t for t in dict.fromkeys(a.personas.split()) if t in vecs]
emotions = [t for t in dict.fromkeys(a.emotions.split()) if t in vecs and t not in personas]
names = personas + emotions


def cos(x, y):
    return torch.nn.functional.cosine_similarity(x, y, dim=-1)  # per layer


rows = []
n_layers = next(iter(vecs.values())).shape[0]
for x, y in itertools.combinations(names, 2):
    c = cos(vecs[x], vecs[y])
    for L in range(1, n_layers):
        rows.append(dict(a=x, b=y, layer=L, cosine=c[L].item()))
df = pd.DataFrame(rows)
os.makedirs("results/figs", exist_ok=True)
df.to_csv("results/cosine.csv", index=False)

# Heatmap at the chosen layer. Diverging: orange (negative) - gray (0) - blue (positive).
M = np.eye(len(names))
for i, x in enumerate(names):
    for j, y in enumerate(names):
        if i != j:
            M[i, j] = cos(vecs[x], vecs[y])[a.layer].item()
cmap = LinearSegmentedColormap.from_list("div", ["#f47230", "#efefef", "#257de0"])
fig, ax = plt.subplots(figsize=(1.1 * len(names) + 2, 1.0 * len(names) + 1.5))
im = ax.imshow(M, cmap=cmap, vmin=-1, vmax=1)
ax.grid(False)
ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
ax.set_yticks(range(len(names)), names)
for i in range(len(names)):
    for j in range(len(names)):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(M[i, j]) > 0.6 else "#191919")
ax.set_title(f"Cosine similarity between trait vectors (layer {a.layer})")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(f"results/figs/cosine_heatmap_L{a.layer}.png", dpi=200)

# Across layers: one line per persona-emotion pair.
fig, ax = plt.subplots(figsize=(8, 4.5))
pairs = [(p, e) for p in personas for e in emotions]
for k, (p, e) in enumerate(pairs[: len(SERIES)]):
    d = df[((df.a == p) & (df.b == e)) | ((df.a == e) & (df.b == p))]
    ax.plot(d.layer, d.cosine, color=SERIES[k], lw=2, label=f"{p} vs {e}")
ax.axhline(0, color=TEXT2, lw=0.8)
ax.axvline(a.layer, color=TEXT2, lw=0.8, ls=":")
ax.set_xlabel("Layer")
ax.set_ylabel("Cosine similarity")
ax.set_title("Persona vs emotion vectors across layers")
ax.legend(frameon=False, fontsize=9, ncol=2)
fig.tight_layout()
fig.savefig("results/figs/cosine_by_layer.png", dpi=200)
print(df[df.layer == a.layer].to_string(index=False))
