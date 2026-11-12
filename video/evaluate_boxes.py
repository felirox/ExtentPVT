# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Box-level detection on annotated video frames (REAL-Colon), as in the video evaluation of the paper.

    python video/evaluate_boxes.py --harvest data/realcolon_test --checkpoint checkpoints/extentpvt_v_s1.pth \\
        --out results/boxes_extentpvt_v_s1.csv

A box counts as detected when the prediction, thresholded at 0.5 at the frame's resolution, covers at least 10 % of
it. A predicted region (connected component) that touches no box is a false positive. With several --checkpoint
options the probabilities are averaged. The output has one row per box (with the polyp's size in mm and histology
from lesion_info.csv) and one row per frame with its false positives (polyp column "frame").
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage

from extentpvt.network import load_model

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
SIZE = 352
MIN_COVER = 0.10


@torch.no_grad()
def frame_prediction(models, rgb: np.ndarray, device) -> np.ndarray:
    x = torch.from_numpy(((cv2.resize(rgb, (SIZE, SIZE)).astype(np.float32) / 255 - MEAN) / STD)
                         .transpose(2, 0, 1)).float()[None].to(device)
    prob = sum(torch.sigmoid(m.segmentation(m(x))) for m in models) / len(models)
    prob = F.interpolate(prob, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    return prob[0, 0].cpu().numpy() > 0.5


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harvest", required=True, help="output folder of harvest_realcolon.py")
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    harvest = Path(a.harvest)
    models = [load_model(c, a.device)[0] for c in a.checkpoint]
    with open(harvest / "lesion_info.csv") as f:
        lesions = {r["unique_object_id"]: r for r in csv.DictReader(f)}
    rows = []
    for path in sorted((harvest / "selection").glob("*.json")):
        video = json.loads(path.read_text())
        for frame, boxes in video["frames"].items():
            file = harvest / "frames" / f"{video['video']}_frames" / frame
            if not file.exists():
                continue
            rgb = cv2.cvtColor(cv2.imread(str(file)), cv2.COLOR_BGR2RGB)
            pred = frame_prediction(models, rgb, a.device)
            components, n = ndimage.label(pred)
            touched = set()
            for polyp, x0, y0, x1, y1 in boxes:
                inside = pred[y0:y1, x0:x1]
                area = max(1, (x1 - x0) * (y1 - y0))
                touched |= set(np.unique(components[y0:y1, x0:x1])) - {0}
                info = lesions.get(polyp, {})
                rows.append({"video": video["video"], "frame": frame, "polyp": polyp,
                             "size_mm": float(info.get("size [mm]", "nan")),
                             "histology": info.get("histology_class", ""),
                             "box_extent": 100 * area / pred.size,
                             "detected": bool(inside.sum() >= MIN_COVER * area)})
            rows.append({"video": video["video"], "frame": frame, "polyp": "frame",
                         "false_positives": n - len(touched)})
    table = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False)
    b, f = table[table.polyp != "frame"], table[table.polyp == "frame"]
    small = b[(b.size_mm <= 5) & (b.histology != "NO POLYP")]
    print(f"{b.polyp.nunique()} polyps, {len(b)} boxes: {100 * b.detected.mean():.1f} % detected; "
          f"diminutive (<= 5 mm, histology-confirmed) {100 * small.detected.mean():.1f} %; "
          f"false positives per frame {f.false_positives.mean():.2f}")


if __name__ == "__main__":
    main()
