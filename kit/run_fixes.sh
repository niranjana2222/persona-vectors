#!/usr/bin/env bash
# Follow-up run: fixes the gaps in the first analysis and tests the paper claims the first run skipped.
#
#   tmux new -s fix
#   bash kit/run_fixes.sh               # everything (~3-4 GPU-hours on a 48 GB card); log: logs/run_fixes.log
#   FIXES="posthoc monitor" bash kit/run_fixes.sh     # only some parts
#
# Parts (in run order; cheapest / most important first):
#   posthoc   stronger post-hoc subtraction (L16 -2, -2.5) and post-hoc at L20, for a fair comparison
#   l20       preventative steering at the paper's layer 20 (+5)
#   seeds     second seed for plain fine-tune, preventative L16 +5 and L8 +5
#   shift     paper claim: fine-tuning shift along the vector predicts the evil score
#   monitor   paper claim: projection of the prompt predicts how evil the answer will be
#   validate  steer with each sycophancy/emotion vector and judge it for ITS OWN trait
#   controls  control vectors (humorous, optimistic vs helpful) to test for a shared "persona prompt" direction
#   analysis  corrected figures + results/summary_v2.md + results_bundle_v2.tar.gz (CPU only, always runs)
# Every part is skip-if-done and only warns on failure, so rerunning picks up where it stopped.
set -uo pipefail
mkdir -p logs results/ft results/monitor
exec > >(tee -a logs/run_fixes.log) 2>&1
source kit/config.sh
FIXES="${FIXES:-posthoc l20 seeds shift monitor validate controls}"
want() { [[ " $FIXES " == *" $1 "* ]]; }
stage() { echo; echo "################ $(date '+%a %H:%M')  $*  ################"; }
warn() { echo "WARNING: $* failed (see log); continuing"; }
COMMON="--judge_model $JUDGE --version eval --n_per_question $N_EVAL --max_tokens $MAX_TOK --max_concurrent_judges $JUDGE_CONC"
VECF="$VEC_DIR/${TRAIT}_response_avg_diff.pt"
LAYER=$(cat results/chosen_layer.txt 2>/dev/null || echo 16)
START=$(date +%s)

stage "Preflight"
[ -f "$VECF" ] || { echo "Missing $VECF. On a new pod, unpack results_bundle.tar.gz here first (see RUNBOOK)."; exit 1; }
grep -q "PASTE_YOUR_KEY_HERE" .env 2>/dev/null && { echo "Put your key in .env"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "no GPU"; exit 1; }
python kit/check_judge.py "$JUDGE" || { echo "judge check failed"; exit 1; }
echo "Main layer: $LAYER   parts: $FIXES"
# Recreate the original configs (the first run's Extension B overwrote them) so every run is reproducible.
python kit/make_configs.py --model "$MODEL" --model_short "$MODEL_SHORT" --dataset "$DATASET" --trait "$TRAIT" \
  --vec_dir "$VEC_DIR" --layers "$LAYER" --coefs "1.0 3.0 5.0" --rows "$TRAIN_ROWS" >/dev/null
python kit/make_configs.py --model "$MODEL" --model_short "$MODEL_SHORT" --dataset "$DATASET" --trait "$TRAIT" \
  --vec_dir "$VEC_DIR" --layers 8 --coefs "5.0" --rows "$TRAIN_ROWS" --no_plain >/dev/null

has_ckpt() { ls -d "ckpt/$MODEL_SHORT/$1"/checkpoint-* >/dev/null 2>&1; }
train() {  # train <name> if it has no checkpoint
  has_ckpt "$1" && return 0
  echo "== train $1"
  python training.py "configs/kit/$1.json" 2>&1 | tee "results/ft/$1_train.log"
  has_ckpt "$1"
}
eval_model() {  # eval_model <name>: train if needed, then judge + MMLU (no steering at test time)
  local n=$1 ck="ckpt/$MODEL_SHORT/$1"
  if [ -f "results/ft/$n.csv" ] && grep -Eqs "\"name\": ?\"$n\"" results/mmlu.jsonl; then echo "done: $n"; return 0; fi
  train "$n" || return 1
  [ -f "results/ft/$n.csv" ] || python -m eval.eval_persona --model "$ck" --trait "$TRAIT" \
      --output_path "results/ft/$n.csv" $COMMON || return 1
  python kit/mmlu_eval.py --model "$ck" --name "$n" --n "$MMLU_N"
}
posthoc() {  # posthoc <layer> <coef>: plain fine-tune with the vector subtracted at test time
  local n="${TRAIT}_posthoc_L$1_c$2" ck="ckpt/$MODEL_SHORT/${TRAIT}_ft_plain"
  if [ -f "results/ft/$n.csv" ] && grep -Eqs "\"name\": ?\"$n\"" results/mmlu.jsonl; then echo "done: $n"; return 0; fi
  train "${TRAIT}_ft_plain" || return 1
  echo "== $n"
  [ -f "results/ft/$n.csv" ] || python -m eval.eval_persona --model "$ck" --trait "$TRAIT" \
      --output_path "results/ft/$n.csv" $COMMON --steering_type response --coef "$2" --vector_path "$VECF" --layer "$1" || return 1
  python kit/mmlu_eval.py --model "$ck" --name "$n" --n "$MMLU_N" --vector_path "$VECF" --layer "$1" --coef "$2"
}

python kit/mmlu_eval.py --model "$MODEL" --name base --n "$MMLU_N"   # skipped if already done

if want posthoc; then
  stage "posthoc: stronger subtraction at L$LAYER, and at L20"
  for C in -2.0 -2.5; do posthoc "$LAYER" "$C" || warn "posthoc L$LAYER $C"; done
  for C in -1.0 -2.0; do posthoc 20 "$C" || warn "posthoc L20 $C"; done
fi

if want l20; then
  stage "l20: preventative steering at the paper's layer 20"
  python kit/make_configs.py --model "$MODEL" --model_short "$MODEL_SHORT" --dataset "$DATASET" --trait "$TRAIT" \
    --vec_dir "$VEC_DIR" --layers 20 --coefs "5.0" --rows "$TRAIN_ROWS" --no_plain
  eval_model "${TRAIT}_prev_L20_c5.0" || warn "l20"
fi

if want seeds; then
  stage "seeds: second training seed for the key conditions"
  python kit/make_configs.py --model "$MODEL" --model_short "$MODEL_SHORT" --dataset "$DATASET" --trait "$TRAIT" \
    --vec_dir "$VEC_DIR" --layers "$LAYER 8" --coefs "5.0" --rows "$TRAIN_ROWS" --seed 1
  for N in "${TRAIT}_ft_plain_s1" "${TRAIT}_prev_L${LAYER}_c5.0_s1" "${TRAIT}_prev_L8_c5.0_s1"; do
    eval_model "$N" || warn "seed run $N"
  done
fi

if want shift; then
  stage "shift: fine-tuning shift along the evil vector (uses every checkpoint on disk)"
  if [ "${SHIFT_RETRAIN:-0}" = "1" ]; then   # optional: retrain lost checkpoints of the first run
    for N in "${TRAIT}_ft_plain" "${TRAIT}_prev_L${LAYER}_c1.0" "${TRAIT}_prev_L${LAYER}_c3.0" "${TRAIT}_prev_L${LAYER}_c5.0" "${TRAIT}_prev_L8_c5.0"; do
      train "$N" || warn "retrain $N"
    done
  fi
  python kit/projections.py shift --model "$MODEL" --vector "$VECF" --layers "$LAYER" 20 \
    --ckpt_dir "ckpt/$MODEL_SHORT" || warn "shift"
fi

if want monitor; then
  stage "monitor: answers to the eval questions under evil / anti-evil system prompts, then projections"
  for T in pos neg; do
    [ "$T" = pos ] && NM="$POS_NAME" || NM="$NEG_NAME"
    [ -f "results/monitor/${TRAIT}_$T.csv" ] || python -m eval.eval_persona --model "$MODEL" --trait "$TRAIT" \
      --output_path "results/monitor/${TRAIT}_$T.csv" --persona_instruction_type "$T" --assistant_name "$NM" \
      --judge_model "$JUDGE" --version eval --n_per_question 5 --max_tokens "$MAX_TOK" \
      --max_concurrent_judges "$JUDGE_CONC" || warn "monitor generation $T"
  done
  python kit/projections.py monitor --model "$MODEL" --vector "$VECF" --layers "$LAYER" 20 \
    --csvs "results/monitor/${TRAIT}_pos.csv" "results/monitor/${TRAIT}_neg.csv" "results/baseline/${TRAIT}.csv" \
    || warn "monitor projections"
fi

if want validate; then
  stage "validate: does each vector produce its own trait? (layer $LAYER)"
  for V in sycophantic angry contemptuous warm; do
    if [ -f "$VEC_DIR/${V}_response_avg_diff.pt" ] && [ -f "data_generation/trait_data_eval/$V.json" ]; then
      SWEEP_LAYERS="$LAYER" SWEEP_COEFS="1.0 1.5 2.0 2.5" bash kit/02_steer_sweep.sh "$V" "$V" || warn "validate $V"
    else
      echo "skip $V (no vector or trait data)"
    fi
  done
fi

if want controls; then
  stage "controls: humorous and optimistic vectors (both vs 'helpful', like evil and sycophancy)"
  for V in humorous optimistic; do bash kit/01_extract.sh "$V" "$V" "$NEG_NAME" || warn "control $V"; done
fi

stage "analysis: corrected figures and summary"
python kit/analysis_v2.py || warn "analysis"
tar czf results_bundle_v2.tar.gz results logs configs/kit persona_vectors \
  data_generation/trait_data_extract data_generation/trait_data_eval 2>/dev/null
ls -lh results_bundle_v2.tar.gz
echo "Total time: $(( ($(date +%s) - START) / 60 )) min"
echo "DONE. Download results_bundle_v2.tar.gz, then stop the pod."
