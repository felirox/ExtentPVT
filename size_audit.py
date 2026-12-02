# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Size audit: compare the lesion sizes of a training set with those of data from a target centre (Eqs. 1-3).

    python size_audit.py --train data/kvasir_train --target data/bkai_x
    python size_audit.py --train data/kvasir_train --target data/bkai_x --scale-aug random
    python size_audit.py --train data/kvasir_train --target-boxes target_boxes.csv

The audit needs only the masks. For each of the ten size bands (and for lesions under 1 % of the frame) it prints
the coverage of the training set C_S, the coverage of the target data C_T and the gap G = C_T - C_S. A positive gap
marks sizes that the target centre has and the training set does not.

With --scale-aug, C_S is the coverage under the training augmentation (Eq. 2): every training mask is passed through
the training pipeline (resize, random rotation, the three training scales and the scale augmentation) --draws times,
and C_S is the share of these samples in each band. The image is not needed for this, so it is not read.

Target data often has boxes instead of masks (most colonoscopy video). --target-boxes reads a CSV with one row per box
and the columns width,height,x0,y0,x1,y1 (frame size, then the box corners in pixels). By default a box's extent is
its area over the frame area, as in the paper's Fig. 4; --box-area ellipse uses the area of the inscribed ellipse
(pi/4 of the box), which is closer to the extent of the lesion's mask.
"""
from __future__ import annotations

import argparse
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from extentpvt.augment import scale_augment
from extentpvt.data import image_mask_pairs, read_mask
from extentpvt.extent import BAND_EDGES, band_coverage, extent

SCALES = (0.75, 1.0, 1.25)


def mask_extents(folders) -> np.ndarray:
    return np.array([extent(read_mask(m)) for f in folders for _, m in image_mask_pairs(f)])


def box_extents(csv_path: str, shape: str) -> np.ndarray:
    """Extents (% of the frame) of the boxes in a CSV with columns width,height,x0,y0,x1,y1."""
    import csv
    factor = np.pi / 4 if shape == "ellipse" else 1.0
    out = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            w, h = float(row["width"]), float(row["height"])
            bw, bh = float(row["x1"]) - float(row["x0"]), float(row["y1"]) - float(row["y0"])
            out.append(100 * factor * bw * bh / (w * h))
    return np.asarray(out)


def augmented_extents(folders, direction: str, p: float, draws: int, size: int, seed: int) -> np.ndarray:
    """Extents of the training samples under the training pipeline, mask path only."""
    random.seed(seed)
    out = []
    for folder in folders:
        for _, path in image_mask_pairs(folder):
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            mask = (cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) >= 127).astype(np.uint8)
            samples = []
            for _ in range(draws):
                m = mask
                if random.random() > 0.5:
                    m = np.asarray(Image.fromarray(mask).rotate(random.randint(-20, 20)))
                samples.append(torch.from_numpy(m.astype(np.float32))[None])
            masks0 = torch.stack(samples)
            for rate in SCALES:
                side = int(round(size * rate / 32) * 32)
                masks = masks0 if rate == 1 else F.interpolate(masks0, size=(side, side), mode="bilinear",
                                                                align_corners=True)
                if direction != "none":
                    masks = scale_augment(masks, masks, p=p, direction=direction)[1]
                out.extend((100 * masks.flatten(1).mean(1)).tolist())
    return np.asarray(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True, help="training folders (images/ and masks/)")
    tg = ap.add_mutually_exclusive_group(required=True)
    tg.add_argument("--target", nargs="+", help="folders of target data (only masks/ is read)")
    tg.add_argument("--target-boxes", help="CSV of target boxes: width,height,x0,y0,x1,y1 per row")
    ap.add_argument("--box-area", default="box", choices=["box", "ellipse"],
                    help="extent of a target box: its own area (as Fig. 4) or its inscribed ellipse's")
    ap.add_argument("--scale-aug", default=None, choices=["random", "out", "in", "none"],
                    help="measure C_S under the training pipeline with this scale augmentation")
    ap.add_argument("--scale-p", type=float, default=0.5)
    ap.add_argument("--draws", type=int, default=50, help="passes through the pipeline per training mask")
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(1)          # the masks are small; a single thread is fastest

    train = (mask_extents(a.train) if a.scale_aug is None else
             augmented_extents(a.train, a.scale_aug, a.scale_p, a.draws, a.size, a.seed))
    target = mask_extents(a.target) if a.target else box_extents(a.target_boxes, a.box_area)
    c_s, c_t = band_coverage(train), band_coverage(target)
    edges = (0.0,) + BAND_EDGES + (100.0,)
    names = [f"band {k + 1:2d}  {edges[k]:5.2f}-{edges[k + 1]:6.2f} %" for k in range(10)] + ["under 1 %"]
    how = "masks as labelled" if a.scale_aug is None else f"{a.scale_aug} scale augmentation, {a.draws} draws"
    what = "lesions" if a.target else f"boxes ({a.box_area} area)"
    print(f"training samples: {len(train)} ({how}); target {what}: {len(target)}")
    print(f"{'size band':28s}{'C_S (%)':>9s}{'C_T (%)':>9s}{'gap':>8s}")
    for name, s, t in zip(names, c_s, c_t):
        print(f"{name:28s}{100 * s:9.1f}{100 * t:9.1f}{100 * (t - s):+8.1f}")


if __name__ == "__main__":
    main()
