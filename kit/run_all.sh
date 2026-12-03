#!/usr/bin/env bash
# Run the whole project in one go, unattended. Safe to rerun: finished pieces are skipped.
#
#   tmux new -s pv            # so it keeps running if your browser disconnects
#   bash kit/run_all.sh       # log: logs/run_all.log
#
# Order: preflight -> 1 extract -> 2 steering sweep (auto-picks the layer) -> 3 fine-tune + eval
#        -> extension A (emotions) -> extension B (extra preventative layer) -> figures + results bundle.
# The replication stages stop the run if they fail; the extensions only log a warning,
# so a problem there never costs you the main results.
# Set AUTO_STOP=1 to stop the pod at the end (only happens if /workspace is a persistent volume).
set -uo pipefail
mkdir -p logs results/figs
exec > >(tee -a logs/run_all.log) 2>&1
source kit/config.sh
START=$(date +%s)
stage() { echo; echo "################ $(date '+%a %H:%M')  $*  ################"; }
die() { echo "FAILED: $*  (see logs/run_all.log; fix and rerun, finished parts are skipped)"; exit 1; }

stage "Preflight"
grep -q "PASTE_YOUR_OPENAI_KEY" .env 2>/dev/null && die "put your OpenAI key in .env (nano .env)"
[ -f .env ] || die ".env missing; run bash kit/00_setup.sh first"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || die "no GPU visible"
df -h . | tail -1
python kit/check_judge.py || die "judge check"

stage "1/6 Baseline + evil vector"
bash kit/01_extract.sh || die "extraction"

stage "2/6 Steering sweep"
bash kit/02_steer_sweep.sh || die "steering sweep"
LAYER=$(python kit/pick_layer.py "$TRAIT" "$LAYER")
export LAYER PREV_LAYERS="$LAYER"
echo ">> Using layer $LAYER for preventative steering, post-hoc steering and cross-steering"

stage "3/6 Fine-tuning: plain, preventative (layer $LAYER), post-hoc + MMLU"
bash kit/03_train_and_eval.sh || die "fine-tuning stage"

stage "4/6 Extension A: sycophancy vector + emotion vectors + cosine + cross-steering"
bash kit/01_extract.sh sycophantic sycophantic helpful || echo "WARNING: sycophancy vector failed (cosine plot will skip it)"
bash kit/04_emotion_extension.sh || echo "WARNING: extension A failed; see log above"

stage "5/6 Extension B: preventative steering at a second layer"
if [ "$LAYER" -ge 8 ]; then L2=$((LAYER - 8)); else L2=$((LAYER + 4)); fi
PREV_LAYERS="$L2" PREV_COEFS="5.0" bash kit/03_train_and_eval.sh \
  || echo "WARNING: extension B failed; see log above"

stage "6/6 Figures + results bundle"
python kit/plot_results.py all || echo "WARNING: plotting failed"
tar czf results_bundle.tar.gz results logs configs/kit persona_vectors \
  data_generation/trait_data_extract data_generation/trait_data_eval 2>/dev/null
ls -lh results_bundle.tar.gz results/figs
echo "Total time: $(( ($(date +%s) - START) / 60 )) min"
echo "DONE. Download results_bundle.tar.gz (it has every CSV, figure and vector)."

if [ "${AUTO_STOP:-0}" = "1" ]; then
  if mountpoint -q /workspace && [[ "$(pwd)" == /workspace/* ]]; then
    echo "Stopping the pod in 2 minutes (files stay on /workspace)."
    sleep 120
    runpodctl stop pod "$RUNPOD_POD_ID" || echo "Could not stop the pod automatically; stop it in the RunPod console."
  else
    echo "Not stopping automatically: /workspace is not a persistent volume, stopping would delete the results."
    echo "Download results_bundle.tar.gz first, then stop the pod in the RunPod console."
  fi
fi
