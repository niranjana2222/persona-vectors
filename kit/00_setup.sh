#!/usr/bin/env bash
# Step 0: install, unpack data, patch the judge. Run from the repo root.
set -euo pipefail
pip install -r requirements.txt
pip install matplotlib
[ -d dataset ] || unzip -q dataset.zip
python kit/patch_judge.py
[ -f .env ] || cp kit/env.template .env
mkdir -p results/figs
echo
echo "Done. Next: put your keys in .env (nano .env), run python kit/check_judge.py, edit kit/emotions.tsv, then: bash kit/run_all.sh"
