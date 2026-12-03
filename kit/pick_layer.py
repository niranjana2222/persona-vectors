"""Pick the steering layer from the sweep (used by run_all.sh).

Rule: for each layer, take the highest trait score among coefficients whose mean coherence
stays >= 70; pick the layer where that is largest. Ties -> the paper's layer if present.
Prints the layer (and writes results/chosen_layer.txt). Falls back to the default if anything is missing.
"""
import os
import sys

import pandas as pd

trait, default = sys.argv[1], int(sys.argv[2])
path = f"results/sweep/vec-{trait}_eval-{trait}/summary.csv"
best = default
try:
    s = pd.read_csv(path)
    s = s[s.coef > 0]
    piv = s.pivot_table(index=["layer", "coef"], columns="metric", values="mean").reset_index()
    ok = piv[piv["coh"] >= 70]
    if len(ok):
        per_layer = ok.groupby("layer")["trait"].max()
        top = per_layer.max()
        cands = per_layer[per_layer >= top - 1e-9].index.tolist()
        best = default if default in cands else int(cands[0])
        print(per_layer.round(1).to_string(), file=sys.stderr)
except Exception as e:  # noqa: BLE001
    print(f"(pick_layer: {e}; using default {default})", file=sys.stderr)
os.makedirs("results", exist_ok=True)
open("results/chosen_layer.txt", "w").write(f"{best}\n")
print(best)
