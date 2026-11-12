# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Segment the images of a folder with ExtentPVT and write one binary mask (0/255 PNG) per image.

    python predict.py --checkpoint checkpoints/extentpvt_s1.pth --images path/to/images --out predictions

With several --checkpoint options the probabilities of the models are averaged before thresholding.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from extentpvt.data import TestSet
from extentpvt.network import load_model


@torch.no_grad()
def probabilities(models, batch, device):
    """Probability maps of a test batch at the native resolution of each image (list of float32 arrays). The logits
    are resized before the sigmoid; several models are averaged as probabilities."""
    x = batch["image"].to(device)
    logits = [m.segmentation(m(x)) for m in models]
    out = []
    for i in range(x.shape[0]):
        size = (int(batch["height"][i]), int(batch["width"][i]))
        prob = sum(torch.sigmoid(F.interpolate(lg[i:i + 1], size=size, mode="bilinear", align_corners=False))
                   for lg in logits) / len(logits)
        out.append(prob[0, 0].float().cpu().numpy())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--images", required=True, help="folder of images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--save-prob", action="store_true", help="also write the probability maps (8-bit PNG)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    models = [load_model(c, a.device)[0] for c in a.checkpoint]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = TestSet(a.images)
    for batch in DataLoader(data, batch_size=8, num_workers=4):
        for name, prob in zip(batch["name"], probabilities(models, batch, a.device)):
            stem = Path(name).stem
            cv2.imwrite(str(out / f"{stem}.png"), (prob > a.threshold).astype(np.uint8) * 255)
            if a.save_prob:
                cv2.imwrite(str(out / f"{stem}_prob.png"), np.round(prob * 255).astype(np.uint8))
    print(f"{len(data)} masks written to {out}")


if __name__ == "__main__":
    main()
