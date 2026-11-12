#!/usr/bin/env bash
# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#
# Every training and evaluation of ExtentPVT and ExtentPVT-V in the paper, in order.
#
#   KVASIR=path/to/Kvasir-SEG POLYPGEN_ZIP=path/to/PolypGen2021_MultiCenterData_v3.zip \
#   KUMC_ZIP=path/to/PolypsSet.zip bash scripts/reproduce.sh
#
# On one GPU this takes about 3 hours for the still-image models and about half a day for ExtentPVT-V, plus the REAL-Colon
# download.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${KVASIR:?set KVASIR to the Kvasir-SEG folder}"
: "${POLYPGEN_ZIP:?set POLYPGEN_ZIP to PolypGen2021_MultiCenterData_v3.zip}"
: "${KUMC_ZIP:?set KUMC_ZIP to PolypsSet.zip}"

# Data
python tools/prepare_kvasir.py --kvasir "$KVASIR" --out data
python tools/prepare_polypgen.py --zip "$POLYPGEN_ZIP" --out data
python video/harvest_realcolon.py --cohorts 002 003 --out data/realcolon_harvest
python video/harvest_realcolon.py --cohorts 001 004 --out data/realcolon_test
python video/harvest_kumc.py --zip "$KUMC_ZIP" --out data/kumc_harvest

# Polyp-PVT and ExtentPVT, five seeds each
for s in 1 2 3 4 5; do
    python train.py --train data/kvasir_train --scale-aug none --colour-p 0 --out runs/polyp_pvt_s$s --seed $s
    python train.py --train data/kvasir_train data/polypgen_c1c2 --out runs/extentpvt_s$s --seed $s
done

# ExtentPVT-V: the video frames are labelled by ExtentPVT (seed 1); per seed, a model trained with the REAL-Colon
# frames added is the second teacher next to ExtentPVT of the same seed
python video/make_pseudo_masks.py --harvest data/realcolon_harvest --checkpoint runs/extentpvt_s1/model.pth \
    --out data/realcolon_train --keep-every 3
python video/make_pseudo_masks.py --harvest data/kumc_harvest --checkpoint runs/extentpvt_s1/model.pth \
    --out data/kumc_train --box-fill-limit 0.95
for s in 1 2 3; do
    python train.py --train data/kvasir_train data/polypgen_c1c2 data/realcolon_train --out runs/realcolon_s$s --seed $s
    python train.py --train data/kvasir_train data/polypgen_c1c2 data/realcolon_train data/kumc_train \
        --teacher runs/extentpvt_s$s/model.pth --teacher runs/realcolon_s$s/model.pth --out runs/extentpvt_v_s$s --seed $s
done

# Held-out PolypGen centres
for m in polyp_pvt extentpvt; do
    python evaluate.py --data data/polypgen_c3c5c6 --checkpoint runs/${m}_s{1,2,3,4,5}/model.pth \
        --out results/${m}_polypgen.csv
done
for metric in dice missed; do
    python compare.py results/extentpvt_polypgen.csv results/polyp_pvt_polypgen.csv \
        --clusters data/polypgen_c3c5c6/clusters.csv --metric $metric
done

# Held-out REAL-Colon centres
for m in extentpvt extentpvt_v; do
    for s in 1 2 3; do
        python video/evaluate_boxes.py --harvest data/realcolon_test --checkpoint runs/${m}_s$s/model.pth \
            --out results/boxes_${m}_s$s.csv
    done
done
python video/compare_boxes.py --reference results/boxes_extentpvt_s{1,2,3}.csv \
    --candidate results/boxes_extentpvt_v_s{1,2,3}.csv
