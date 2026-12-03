#!/usr/bin/env bash
# Extension A: do persona vectors overlap with emotion vectors?
#  1) generate trait data for each emotion (if missing) from kit/emotions.tsv
#  2) extract a vector per emotion
#  3) cosine similarity between persona and emotion vectors at every layer
#  4) cross-steering: steer with each emotion vector, judge for the persona trait
# kit/emotions.tsv has one emotion per line, TAB-separated:
#   name <TAB> positive assistant name <TAB> negative assistant name <TAB> description
# Rewrite the descriptions in your own words before running: they define what each vector means.
set -euo pipefail
source kit/config.sh

NAMES=""
while IFS=$'\t' read -r T P N D <&3; do   # fd 3 so inner commands can't eat the file's lines
  [ -z "${T:-}" ] && continue
  case "$T" in \#*) continue ;; esac
  NAMES="$NAMES $T"
  if [ ! -f "data_generation/trait_data_eval/${T}.json" ]; then
    python kit/gen_trait_data.py --trait "$T" --description "$D"
  fi
  bash kit/01_extract.sh "$T" "$P" "$N"
done 3< kit/emotions.tsv

python kit/cosine_sim.py --vec_dir "$VEC_DIR" --personas "$TRAIT sycophantic" --emotions "$NAMES" --layer "$LAYER"

# Cross-steering at the chosen layer only (cheap): emotion vector in, persona score out.
for T in $NAMES; do
  SWEEP_LAYERS="$LAYER" bash kit/02_steer_sweep.sh "$T" "$TRAIT"
done
