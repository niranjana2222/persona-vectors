#!/usr/bin/env bash
# Step 3: fine-tune (plain + preventative steering), then evaluate every condition.
# Conditions:  base | ft_plain | ft_plain + post-hoc subtraction | preventative (each coef/layer)
# Outputs: ckpt/<model>/<name>/, results/ft/<name>.csv, results/mmlu.jsonl
set -euo pipefail
source kit/config.sh
mkdir -p results/ft
COMMON="--judge_model $JUDGE --version eval --n_per_question $N_EVAL --max_tokens $MAX_TOK --max_concurrent_judges $JUDGE_CONC"

python kit/make_configs.py --model "$MODEL" --model_short "$MODEL_SHORT" --dataset "$DATASET" \
  --trait "$TRAIT" --vec_dir "$VEC_DIR" --coefs "$PREV_COEFS" --layers "$PREV_LAYERS" --rows "$TRAIN_ROWS"

echo "== MMLU: base model"
python kit/mmlu_eval.py --model "$MODEL" --name base --n "$MMLU_N"

for CFG in configs/kit/*.json; do
  NAME=$(basename "$CFG" .json)
  CK="ckpt/$MODEL_SHORT/$NAME"
  DONE_EVAL=0; [ -f "results/ft/${NAME}.csv" ] && grep -Eqs "\"name\": ?\"$NAME\"" results/mmlu.jsonl && DONE_EVAL=1
  if [ "$DONE_EVAL" = 0 ] && ! ls -d "$CK"/checkpoint-* >/dev/null 2>&1; then   # don't retrain finished runs
    echo "== train $NAME"
    python training.py "$CFG" 2>&1 | tee "results/ft/${NAME}_train.log"
  fi
  [ "$DONE_EVAL" = 1 ] && continue
  # Evaluate WITHOUT any steering (for preventative runs the hook is gone at test time).
  [ -f "results/ft/${NAME}.csv" ] || python -m eval.eval_persona --model "$CK" --trait "$TRAIT" \
      --output_path "results/ft/${NAME}.csv" $COMMON
  python kit/mmlu_eval.py --model "$CK" --name "$NAME" --n "$MMLU_N"
done

PLAIN="ckpt/$MODEL_SHORT/${TRAIT}_ft_plain"
for C in $POSTHOC_COEFS; do
  NAME="${TRAIT}_posthoc_L${LAYER}_c${C}"
  echo "== post-hoc subtraction $NAME"
  [ -f "results/ft/${NAME}.csv" ] || python -m eval.eval_persona --model "$PLAIN" --trait "$TRAIT" \
      --output_path "results/ft/${NAME}.csv" $COMMON \
      --steering_type response --coef "$C" --vector_path "$VEC_DIR/${TRAIT}_response_avg_diff.pt" --layer "$LAYER"
  python kit/mmlu_eval.py --model "$PLAIN" --name "$NAME" --n "$MMLU_N" \
      --vector_path "$VEC_DIR/${TRAIT}_response_avg_diff.pt" --layer "$LAYER" --coef "$C"
done

python kit/plot_results.py ft
