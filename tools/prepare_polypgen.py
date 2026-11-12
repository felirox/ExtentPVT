# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Extract the PolypGen frames used in the paper from the PolypGen release (Ali et al., 2023).

    python tools/prepare_polypgen.py --zip PolypGen2021_MultiCenterData_v3.zip --out data

Writes
  data/polypgen_c1c2       the 497 single frames of centres C1 and C2 that are added to the training set of ExtentPVT
  data/polypgen_c3c5c6     the 709 held-out single frames of centres C3, C5 and C6, with clusters.csv for compare.py

Both lists are in data/splits. They contain the frames with a lesion, without the frames that duplicate an image of
another public polyp dataset; a cluster groups near-duplicate frames. Masks are binarised at grey level 127.
"""
from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

SPLITS = Path(__file__).resolve().parents[1] / "data" / "splits"
ROOT = "PolypGen2021_MultiCenterData_v3/"


def frame_name(rel: str) -> str:
    """C1_100H0050 for data_C1/images_C1/100H0050.jpg; names that already start with the centre are kept."""
    p = Path(rel)
    centre = p.parts[0][-2:]
    return p.stem if p.stem.startswith(centre + "_") else f"{centre}_{p.stem}"


def extract(archive: zipfile.ZipFile, frames: list[str], dst: Path) -> None:
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "masks").mkdir(exist_ok=True)
    for rel in frames:
        p = Path(rel)
        name = frame_name(rel)
        mask_member = f"{ROOT}{p.parent.as_posix().replace('images_', 'masks_')}/{p.stem}_mask.jpg"
        mask = np.array(Image.open(io.BytesIO(archive.read(mask_member))).convert("L")) > 127
        (dst / "images" / f"{name}.jpg").write_bytes(archive.read(ROOT + rel))
        Image.fromarray(mask.astype(np.uint8) * 255).save(dst / "masks" / f"{name}.png")
    print(f"{dst}: {len(frames)} frames")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, help="PolypGen2021_MultiCenterData_v3.zip")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    archive = zipfile.ZipFile(a.zip)
    train = (SPLITS / "polypgen_c1c2_train.txt").read_text().split()
    extract(archive, train, Path(a.out) / "polypgen_c1c2")
    with open(SPLITS / "polypgen_c3c5c6_test.csv") as f:
        test = list(csv.DictReader(f))
    dst = Path(a.out) / "polypgen_c3c5c6"
    extract(archive, [r["image"] for r in test], dst)
    with open(dst / "clusters.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "cluster"])
        for r in test:
            w.writerow([f"{frame_name(r['image'])}.jpg", r["cluster"]])


if __name__ == "__main__":
    main()
