# Ordinal Scoring of Building Damage Severity from UAV Imagery

Code for the article *Ordinal Scoring of Building Damage Severity from UAV Imagery: From Pixel Maps to Calibrated Building Counts* (I. Dhahri, M. Golabi, K. Hammoudi, L. Idoumghar).

A SegFormer (MiT-B2) network segments each UAV frame and gives every building pixel a distribution over four ordered damage levels: intact, minor, major, destroyed. These distributions are calibrated with a temperature and summed into the number of buildings per damage level in the frame, with a 95% interval. Each building can also be given a damage score between 0 (intact) and 3 (destroyed).

Four designs are compared:

| Article | Run name | Semantic head | Severity |
|---|---|---|---|
| J/N | `segformer_j6none_s*` | joint, 6 classes (background, 4 building levels, road) | nominal: the 4 building logits |
| J/O | `segformer_j6ord_s*` | joint, 6 classes | ordinal: CORN head, 3 logits |
| F/N | `segformer_f3nom_s*` | factorized, 3 classes (background, building, road) | nominal: softmax head, 4 logits |
| F/O | `segformer_f3ord_s*` | factorized, 3 classes | ordinal: CORN head, 3 logits |

This repository holds the code for Tables 1 to 3 and Figures 3 and 4. Datasets and trained checkpoints are not included.

## Contents

```
train.py                            trains one design
evaluate.py                         pixel metrics and per-frame outputs on a split
data/dataset.py                     RescueNet loader and label mapping
models/net.py                       encoder, decoder, semantic and severity heads
losses/corn.py                      dense CORN loss, nominal loss, decoding
utils/                              metrics, building counts, plots
tools/footprint_stats.py            mean building footprint per level (training split)
tools/fit_temperatures.py           temperature of each run (validation split)
tools/make_fig_qualitative.py       Figures 3 and 4, building damage score
tools/crasar_prepare.py             downloads and tiles CRASAR-U-DROIDs (Figure 4)
paper/impact_analysis.py            area-based counts, dispersion, 95% intervals
paper/tables_round2.py              Tables 1 to 3 (LaTeX rows)
paper/data/                         footprints, temperatures and dispersions of the article
scripts/train_all.sh                the twelve training runs (settings and seeds)
scripts/calibrate_and_evaluate.sh   calibration on validation, evaluation on test
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The code was checked with Python 3.11 and the package versions listed in `requirements.txt`. The first training run downloads the ImageNet weights of the encoder.

## Data

### RescueNet

Download the semantic segmentation dataset from the links on its [official page](https://github.com/BinaLab/RescueNet-A-High-Resolution-Post-Disaster-UAV-Dataset-for-Semantic-Segmentation) and arrange the official split (3,595 / 449 / 450 frames) as:

```
rescue/train/images/<id>.jpg    rescue/train/labels/<id>_lab.png
rescue/val/images/...           rescue/val/labels/...
rescue/test/images/...          rescue/test/labels/...
```

**Check the label numbering of your copy before training.** The code expects single-channel masks with ids 0 to 11, where 3, 4, 5, 6 are the intact, minor, major and destroyed buildings and 8 is the road. The dataset page lists its classes in a different order. A copy with another numbering is read without any error and gives wrong levels; in that case adapt `RAW_TO_SEMANTIC` in `data/dataset.py`.

### CRASAR-U-DROIDs (Figure 4 only)

The dataset is on [Hugging Face](https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs) (CC BY 4.0). It is never used for training. This command downloads the orthomosaics of the test split one at a time, cuts them into tiles under `crasar/tiles/` and deletes each GeoTIFF afterwards (66 GB to download in total, 18 GB for the largest file):

```bash
python tools/crasar_prepare.py
```

Figure 4 shows three tiles of `20211214-Mayfield`. To prepare only that one, add `--only 20211214-Mayfield` and use `--no-sheet` when drawing the figure.

## Reproducing the results

Run everything from the root of the repository. `DATA` is the RescueNet folder (default `./rescue`).

**1. Train the twelve runs** (four designs, seeds 1, 2, 3, 60 epochs, whole frames at 1024 x 768, batch of 4). The article's runs used two GPUs; `train.py` uses all visible GPUs.

```bash
DATA=./rescue ./scripts/train_all.sh
DESIGNS=f3ord SEEDS=1 ./scripts/train_all.sh     # or a single run
```

**2. Calibrate and evaluate.** The temperature and the dispersion are fitted on validation, then applied unchanged to test. This replaces the article's values in `paper/data/calib_r2/` with those of your runs.

```bash
DATA=./rescue ./scripts/calibrate_and_evaluate.sh
```

**3. Tables and figures.**

| Item | Command | Output |
|---|---|---|
| Table 1 | `python paper/tables_round2.py` | `paper/sections/generated/r2_accuracy.tex` |
| Table 2 | same command | `paper/sections/generated/r2_counts.tex` |
| Table 3 | same command | `paper/sections/generated/r2_perm.tex` |
| Figure 3 | `python tools/make_fig_qualitative.py --data ./rescue` | `paper/fig3_qualitative.pdf`, `.png` |
| Figure 4 | `python tools/make_fig_qualitative.py --dataset crasar` | `paper/fig4_crasar_qualitative.pdf`, `.png` |

Notes:

- The tables need all twelve runs. `r2_accuracy.tex` has one more column than Table 1, the ranked probability score, placed before the ECE. Its NLL, ranked probability score and ECE are computed per ground-truth building, from the mean level distribution over the building's pixels.
- The figures need `runs/segformer_j6none_s1/best.pt` and `runs/segformer_f3ord_s1/best.pt`. They accept only checkpoints trained with the unmodified training code of this repository, identified by a hash stored in the checkpoint (`CODE_HASH` in the script). If you edit a file listed in `TRAINING_SOURCES` in `train.py`, update that value.
- The figures run on the CPU by default; add `--device cuda` to use a GPU.
- The mean footprints in `paper/data/footprints.json` come from `python tools/footprint_stats.py --data ./rescue`.

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets keep their own licences.
