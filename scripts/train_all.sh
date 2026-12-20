#!/bin/bash
# Train the twelve runs of the article: four designs x seeds 1, 2, 3, whole frames
# at 1024 x 768, 60 epochs, batch 4. Settings as stored in the article's checkpoints.
#
#   DATA=/path/to/RescueNet ./scripts/train_all.sh                # all twelve
#   DESIGNS=f3ord SEEDS=1 ./scripts/train_all.sh                  # one run
#
# j6none = J/N, j6ord = J/O, f3nom = F/N, f3ord = F/O. Interrupted runs resume.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-./rescue}; WORKERS=${WORKERS:-16}
for c in ${DESIGNS:-j6none j6ord f3nom f3ord}; do
  case "$c" in
    j6none) SEM=joint6; SEV=none ;;
    j6ord)  SEM=joint6; SEV=ordinal ;;
    f3nom)  SEM=fact3;  SEV=nominal ;;
    f3ord)  SEM=fact3;  SEV=ordinal ;;
    *) echo "unknown design $c"; exit 1 ;;
  esac
  for s in ${SEEDS:-1 2 3}; do
    python -u train.py --data "$DATA" --arch segformer \
      --sem "$SEM" --sev "$SEV" --seed "$s" --preproc frame --focal 0 \
      --epochs 60 --batch 4 --crop 512 --eval-size 1024 \
      --workers "$WORKERS" --out "runs/segformer_${c}_s${s}" --resume
  done
done
