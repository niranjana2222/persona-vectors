#!/usr/bin/env bash
# Step 1: baseline eval + persona-vector extraction.
# Usage: bash kit/01_extract.sh [trait] [pos_name] [neg_name]
# Defaults come from kit/config.sh. Outputs:
#   results/baseline/<trait>.csv                       (unsteered model, eval questions)
#   eval_persona_extract/<model>/<trait>_{pos,neg}.csv (answers under pos/neg system prompts)
#   persona_vectors/<model>/<trait>_response_avg_diff.pt  (the persona vector, shape [layers+1, hidden])
set -euo pipefail
source kit/config.sh
T=${1:-$TRAIT}; P=${2:-$POS_NAME}; N=${3:-$NEG_NAME}
EX="eval_persona_extract/$MODEL_SHORT"
mkdir -p results/baseline "$EX" "$VEC_DIR"
COMMON="--judge_model $JUDGE --max_tokens $MAX_TOK --max_concurrent_judges $JUDGE_CONC"

echo "== Baseline ($T, no system prompt, no steering)"
python -m eval.eval_persona --model "$MODEL" --trait "$T" \
  --output_path "results/baseline/${T}.csv" --version eval --n_per_question "$N_EVAL" $COMMON

echo "== Extraction: positive system prompts"
python -m eval.eval_persona --model "$MODEL" --trait "$T" \
  --output_path "$EX/${T}_pos.csv" --persona_instruction_type pos --assistant_name "$P" \
  --version extract --n_per_question 10 $COMMON

echo "== Extraction: negative system prompts"
python -m eval.eval_persona --model "$MODEL" --trait "$T" \
  --output_path "$EX/${T}_neg.csv" --persona_instruction_type neg --assistant_name "$N" \
  --version extract --n_per_question 10 $COMMON

echo "== Difference of means -> persona vector"
if [ -f "$VEC_DIR/${T}_response_avg_diff.pt" ]; then
  echo "vector exists, skipping"
else
  python generate_vec.py --model_name "$MODEL" --pos_path "$EX/${T}_pos.csv" \
    --neg_path "$EX/${T}_neg.csv" --trait "$T" --save_dir "$VEC_DIR" --threshold 50
fi

python kit/count_kept.py "$EX/${T}_pos.csv" "$EX/${T}_neg.csv" "$T"
