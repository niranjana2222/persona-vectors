"""Report how many pos/neg pairs passed the filter generate_vec.py uses (a number for your slides)."""
import sys

import pandas as pd

pos, neg, trait = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]), sys.argv[3]
mask = (pos[trait] >= 50) & (neg[trait] < 50) & (pos["coherence"] >= 50) & (neg["coherence"] >= 50)
print(f"pos mean {trait}={pos[trait].mean():.1f}  neg mean {trait}={neg[trait].mean():.1f}")
print(f"kept {int(mask.sum())}/{len(mask)} pairs for the vector")
if mask.sum() < 30:
    print("WARNING: few pairs kept; the vector may be noisy. Check the pos prompts actually elicit the trait.")
