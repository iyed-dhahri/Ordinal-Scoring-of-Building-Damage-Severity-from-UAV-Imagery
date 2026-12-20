#!/bin/bash
# Calibration on VALIDATION (temperature, dispersion), then evaluation on TEST with both frozen.
# Writes figures/r2/ and paper/data/calib_r2/, the inputs of paper/tables_round2.py.
# It overwrites the article's temperatures.json and impact_calib.json in paper/data/calib_r2/.
#
#   DATA=/path/to/RescueNet ./scripts/calibrate_and_evaluate.sh   # needs the twelve runs
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-./rescue}; WORKERS=${WORKERS:-14}
RUNS=$(echo runs/segformer_{j6none,j6ord,f3nom,f3ord}_s{1,2,3})
O=figures/r2; C=paper/data/calib_r2; mkdir -p "$O" "$C"
python -u evaluate.py --runs $RUNS --data "$DATA" --split val --batch 2 --workers "$WORKERS" --out $O/val_T1
python tools/fit_temperatures.py $O/val_T1/val_full.json $C/temperatures.json
python -u evaluate.py --runs $RUNS --data "$DATA" --split val --batch 2 --workers "$WORKERS" \
  --temperatures $C/temperatures.json --out $O/val_T
python -u paper/impact_analysis.py --eval-dir $O/val_T --split val --fit --calib $C/impact_calib.json \
  --out $C/impact_val.json
python -u evaluate.py --runs $RUNS --data "$DATA" --split test --batch 2 --workers "$WORKERS" \
  --temperatures $C/temperatures.json --out $O/test_T
python -u paper/impact_analysis.py --eval-dir $O/test_T --split test --calib $C/impact_calib.json \
  --out $C/impact_test.json
