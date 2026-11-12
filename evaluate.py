# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Score one or more checkpoints on a test folder (images/ and masks/), by lesion size.

    python evaluate.py --data data/polypgen_c3c5c6 --checkpoint checkpoints/extentpvt_s{1,2,3,4,5}.pth \\
        --out results/extentpvt_polypgen.csv

Each checkpoint is scored separately (one per seed); the table averages over them. A prediction is the segmentation
thresholded at 0.5 at the native resolution of the mask, Dice is reported on a 0-100 scale, and a lesion counts as
missed when its Dice is below 10. The per-image scores are written to --out for compare.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from extentpvt.data import TestSet, image_mask_pairs, read_mask
from extentpvt.extent import MISSED_BELOW, band, dice, extent, size_groups
from extentpvt.network import checkpoint_name, load_model
from predict import probabilities


def score(checkpoint: str, data: Path, device: str) -> pd.DataFrame:
    model, _ = load_model(checkpoint, device)
    masks = {image.name: mask for image, mask in image_mask_pairs(data)}
    rows = []
    for batch in DataLoader(TestSet(data / "images"), batch_size=8, num_workers=4):
        for name, prob in zip(batch["name"], probabilities([model], batch, device)):
            reference = read_mask(masks[name])
            rows.append({"checkpoint": checkpoint_name(checkpoint), "image": name, "extent": extent(reference),
                         "dice": dice(reference, prob > 0.5)})
    return pd.DataFrame(rows)


def summary(scores: pd.DataFrame) -> pd.DataFrame:
    """Dice (0-100) and missed lesions (%) per size group, averaged over checkpoints."""
    per_image = scores.drop_duplicates("image").set_index("image").extent
    rows = []
    for group, sel in size_groups(per_image.to_numpy()).items():
        images = set(per_image.index[sel])
        part = scores[scores.image.isin(images)]
        if part.empty:
            continue
        by_ckpt = part.groupby("checkpoint").dice
        rows.append({"lesions": group, "n": len(images), "Dice": 100 * by_ckpt.mean().mean(),
                     "missed (%)": 100 * by_ckpt.apply(lambda d: (d < MISSED_BELOW).mean()).mean()})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with images/ and masks/")
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--out", default=None, help="CSV of per-image scores")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    if len({checkpoint_name(c) for c in a.checkpoint}) != len(a.checkpoint):
        raise SystemExit("two checkpoints have the same name; give each run its own folder or file name")
    scores = pd.concat([score(c, Path(a.data), a.device) for c in a.checkpoint], ignore_index=True)
    scores["band"] = band(scores.extent.to_numpy())
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(a.out, index=False)
    print(f"{scores.image.nunique()} images, {len(a.checkpoint)} checkpoint(s)")
    print(summary(scores).to_string(index=False, float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main()
