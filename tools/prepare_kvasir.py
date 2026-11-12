# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Lay out Kvasir-SEG in the split used in the paper (800 training, 100 validation and 100 test images; the public
split of MedCLIPSeg, Koleilat et al., 2026).

    python tools/prepare_kvasir.py --kvasir path/to/Kvasir-SEG --out data

Reads Kvasir-SEG/images/*.jpg and Kvasir-SEG/masks/*.jpg (https://datasets.simula.no/kvasir-seg/) and writes
data/kvasir_{train,val,test}/images (copies) and masks (binarised at grey level 127, PNG).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

SPLIT = Path(__file__).resolve().parents[1] / "data" / "splits" / "kvasir_seg.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kvasir", required=True, help="the Kvasir-SEG folder (with images/ and masks/)")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    src = Path(a.kvasir)
    for part, names in json.loads(SPLIT.read_text()).items():
        dst = Path(a.out) / f"kvasir_{part}"
        (dst / "images").mkdir(parents=True, exist_ok=True)
        (dst / "masks").mkdir(exist_ok=True)
        for name in names:
            shutil.copyfile(src / "images" / f"{name}.jpg", dst / "images" / f"{name}.jpg")
            mask = cv2.imread(str(src / "masks" / f"{name}.jpg"), cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(str(dst / "masks" / f"{name}.png"), (mask >= 127).astype(np.uint8) * 255)
        print(f"{dst}: {len(names)} images")


if __name__ == "__main__":
    main()
