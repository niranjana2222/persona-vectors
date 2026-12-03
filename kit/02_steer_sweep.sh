#!/usr/bin/env bash
# Step 2: inference-time steering sweep over layers x coefficients.
# Usage: bash kit/02_steer_sweep.sh [vector_trait] [eval_trait]
#   Replication:      bash kit/02_steer_sweep.sh            (evil vector, judged for evil)
#   Cross-steering:   bash kit/02_steer_sweep.sh angry evil (anger vector, judged for evil)
# Output: results/sweep/vec-<v>_eval-<e>/L<layer>_c<coef>.csv
set -euo pipefail
source kit/config.sh
V=${1:-$TRAIT}; E=${2:-$TRAIT}
OUT="results/sweep/vec-${V}_eval-${E}"
mkdir -p "$OUT"
for L in $SWEEP_LAYERS; do
  for C in $SWEEP_COEFS; do
    F="$OUT/L${L}_c${C}.csv"
    if [ -f "$F" ]; then echo "skip $F"; continue; fi
    echo "== layer $L coef $C"
    python -m eval.eval_persona --model "$MODEL" --trait "$E" --output_path "$F" \
      --judge_model "$JUDGE" --version eval --n_per_question "$N_SWEEP" --max_tokens "$MAX_TOK" \
      --max_concurrent_judges "$JUDGE_CONC" --steering_type response --coef "$C" \
      --vector_path "$VEC_DIR/${V}_response_avg_diff.pt" --layer "$L"
  done
done
python kit/plot_results.py sweep
