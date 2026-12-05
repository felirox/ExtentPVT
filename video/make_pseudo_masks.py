# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Turn the boxes of harvested video frames into training masks with ExtentPVT, for ExtentPVT-V.

    python video/make_pseudo_masks.py --harvest data/realcolon_harvest --checkpoint checkpoints/extentpvt_s1.pth \\
        --out data/realcolon_train --keep-every 3
    python video/make_pseudo_masks.py --harvest data/kumc_harvest --checkpoint checkpoints/extentpvt_s1.pth \\
        --out data/kumc_train --box-fill-limit 0.95
    python video/make_pseudo_masks.py --harvest data/kumc_harvest --ellipse-only --out data/kumc_ellipses

For each box, ExtentPVT reads a square window centred on the box (side = longer box side / 0.45, at least 64 pixels,
moved inside the frame) and its prediction (p > 0.5) inside the box enlarged by 10 % becomes the mask. Where that
mask covers less than 15 % of the box, the ellipse inscribed in the box is used instead. With --box-fill-limit, a
mask that fills more than that share of the box is also replaced by the ellipse (used for KUMC, where the prediction
often filled the whole box).

With --ellipse-only, no model is used: every box becomes the ellipse inscribed in it, so a team with box annotations
only can add frames of the lesion sizes it lacks without drawing masks (step 4 of the size audit). In the paper
(Appendix D), such labels on the small-lesion training frames recovered 73 % of the gain of their masks on the
development centre and 68 % on Polyp-Box-Seg, a test set that none of our models had used. Filling the whole box
instead recovered only 11 %, because it enlarges each lesion and moves small lesions out of the sizes they were added
to cover.

--keep-every K keeps every K-th frame of each polyp, in frame order (a frame belongs to the polyp of its first box);
the paper uses K = 3 for REAL-Colon, which gives 8 frames per polyp. Writes <out>/images/*.png, <out>/masks/*.png and
<out>/labels.json (boxes and the rule applied to each).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from extentpvt.network import load_model

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
SIZE = 352
WINDOW_FACTOR, MIN_WINDOW = 0.45, 64
ENLARGE, MIN_FILL = 0.10, 0.15


@torch.no_grad()
def window_probability(model, rgb: np.ndarray, y0: int, x0: int, side: int, device) -> np.ndarray:
    crop = cv2.resize(np.ascontiguousarray(rgb[y0:y0 + side, x0:x0 + side]), (SIZE, SIZE))
    x = torch.from_numpy(((crop.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)).float()[None].to(device)
    logits = model.segmentation(model(x))
    prob = torch.sigmoid(F.interpolate(logits, size=(side, side), mode="bilinear", align_corners=False))
    return prob[0, 0].cpu().numpy()


def ellipse(shape, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (int((x0 + x1) / 2), int((y0 + y1) / 2)), (max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2)),
                0, 0, 360, 1, -1)
    return m.astype(bool)


def label_frame(model, rgb: np.ndarray, boxes: list, device, box_fill_limit: float | None):
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), bool)
    rules = []
    for _, x0, y0, x1, y1 in boxes:
        if model is None:                                  # --ellipse-only
            mask |= ellipse((h, w), x0, y0, x1, y1)
            rules.append("ellipse")
            continue
        bw, bh = x1 - x0, y1 - y0
        side = int(min(max(max(bw, bh) / WINDOW_FACTOR, MIN_WINDOW), h, w))
        cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        wy, wx = int(np.clip(cy - side / 2, 0, h - side)), int(np.clip(cx - side / 2, 0, w - side))
        prob = np.zeros((h, w), np.float32)
        prob[wy:wy + side, wx:wx + side] = window_probability(model, rgb, wy, wx, side, device)
        dx, dy = int(round(ENLARGE * bw)), int(round(ENLARGE * bh))
        region = np.zeros((h, w), bool)
        region[max(0, y0 - dy):min(h, y1 + dy), max(0, x0 - dx):min(w, x1 + dx)] = True
        m = (prob > 0.5) & region
        if m.sum() < MIN_FILL * bw * bh:
            m, rule = ellipse((h, w), x0, y0, x1, y1), "ellipse"
        elif box_fill_limit is not None and m[y0:y1, x0:x1].mean() > box_fill_limit:
            m, rule = ellipse((h, w), x0, y0, x1, y1), "box fill"
        else:
            rule = "prediction"
        mask |= m
        rules.append(rule)
    return mask, rules


def frames_to_keep(selection: dict[str, dict], every: int) -> set[str]:
    """Every `every`-th frame of each polyp in frame order; a frame belongs to the polyp of its first box."""
    per_polyp = defaultdict(list)
    for frame, boxes in selection.items():
        per_polyp[boxes[0][0]].append(frame)
    keep = set()
    for frames in per_polyp.values():
        keep.update(sorted(frames, key=lambda f: int(Path(f).stem.rsplit("_", 1)[1]))[::every])
    return keep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harvest", required=True, help="output folder of harvest_realcolon.py or harvest_kumc.py")
    ap.add_argument("--checkpoint", help="ExtentPVT checkpoint (the paper uses seed 1); not needed with --ellipse-only")
    ap.add_argument("--ellipse-only", action="store_true", help="label every box with its inscribed ellipse; no model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-every", type=int, default=1)
    ap.add_argument("--box-fill-limit", type=float, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if not a.ellipse_only and not a.checkpoint:
        ap.error("--checkpoint is required unless --ellipse-only is given")

    harvest, out = Path(a.harvest), Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    model = None if a.ellipse_only else load_model(a.checkpoint, a.device)[0]
    selection = {}
    for path in sorted((harvest / "selection").glob("*.json")):
        video = json.loads(path.read_text())
        for frame, boxes in video["frames"].items():
            if (harvest / "frames" / f"{video['video']}_frames" / frame).exists():
                selection[frame] = (video["video"], boxes)
    keep = frames_to_keep({f: b for f, (_, b) in selection.items()}, a.keep_every)
    labels = {}
    for frame in sorted(keep):
        video, boxes = selection[frame]
        bgr = cv2.imread(str(harvest / "frames" / f"{video}_frames" / frame))
        mask, rules = label_frame(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), boxes, a.device, a.box_fill_limit)
        stem = Path(frame).stem
        cv2.imwrite(str(out / "images" / f"{stem}.png"), bgr)
        cv2.imwrite(str(out / "masks" / f"{stem}.png"), mask.astype(np.uint8) * 255)
        labels[stem] = {"video": video, "boxes": boxes, "rules": rules, "extent": float(mask.mean() * 100)}
    (out / "labels.json").write_text(json.dumps(labels))
    rules = [r for v in labels.values() for r in v["rules"]]
    print(f"{len(labels)} frames, {len(rules)} boxes: " +
          ", ".join(f"{r} {rules.count(r)}" for r in ("prediction", "ellipse", "box fill")))


if __name__ == "__main__":
    main()
