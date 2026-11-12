# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Train ExtentPVT or ExtentPVT-V.

ExtentPVT is Polyp-PVT trained on Kvasir-SEG and the PolypGen C1/C2 frames, with random-direction scale augmentation
and colour augmentation:

    python train.py --train data/kvasir_train data/polypgen_c1c2 --out runs/extentpvt_s1 --seed 1

ExtentPVT-V adds the box-annotated video frames, labelled by ExtentPVT (video/make_pseudo_masks.py), and a
distillation loss toward the mean prediction of ExtentPVT and of a model trained with the REAL-Colon frames added:

    python train.py --train data/kvasir_train data/polypgen_c1c2 data/realcolon_train --out runs/realcolon_s1 --seed 1
    python train.py --train data/kvasir_train data/polypgen_c1c2 data/realcolon_train data/kumc_train \\
        --teacher runs/extentpvt_s1/model.pth --teacher runs/realcolon_s1/model.pth --out runs/extentpvt_v_s1 --seed 1

Common protocol: 352-pixel input, each batch trained at 0.75, 1 and 1.25 times that size, rotation within 20 degrees
at probability 0.5, 20 epochs at batch size 16, Adam at 1e-4 with a cosine decay to 1e-6, gradients clamped to 0.5,
and an exponential moving average of the weights (decay 0.999), which is what `model.pth` holds.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from extentpvt.augment import colour_augment, scale_augment
from extentpvt.data import TrainingSet
from extentpvt.losses import distillation_loss, structure_loss
from extentpvt.network import ExtentPVTNet, checkpoint_name, load_model, predict_probability
from extentpvt.training import WeightAverage, clamp_gradients, cosine_lr, seed_everything

SCALES = (0.75, 1.0, 1.25)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True, help="dataset folders, each with images/ and masks/")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--scale-aug", default="random", choices=["random", "out", "in", "none"],
                    help="direction of scale augmentation (default random, as in ExtentPVT)")
    ap.add_argument("--scale-p", type=float, default=0.5, help="probability of scale augmentation per sample")
    ap.add_argument("--colour-p", type=float, default=0.5,
                    help="probability of colour augmentation per sample (0 turns it off)")
    ap.add_argument("--teacher", action="append", default=[], metavar="CKPT",
                    help="checkpoint of a fixed teacher for the distillation loss; repeat for several")
    ap.add_argument("--distill-weight", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many optimiser steps (testing)")
    return ap.parse_args()


def main() -> None:
    a = parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / "log.txt", "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    seed_everything(a.seed)
    dataset = TrainingSet(a.train, size=a.size)

    def worker_init(worker_id: int) -> None:
        random.seed(a.seed + worker_id)
        np.random.seed(a.seed + worker_id)

    loader = DataLoader(dataset, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                        worker_init_fn=worker_init, pin_memory=True, drop_last=False)
    model = ExtentPVTNet(pretrained_encoder=True).to(a.device)
    optimizer = torch.optim.Adam(model.parameters(), a.lr)
    average = WeightAverage(model, 0.999)
    teachers = []
    for path in a.teacher:
        teacher, cfg = load_model(path, a.device)
        if cfg.get("size", a.size) != a.size:
            raise SystemExit(f"{path} was trained at size {cfg['size']}, not {a.size}")
        teachers.append(teacher.requires_grad_(False))

    config = {"size": a.size, "seed": a.seed, "epochs": a.epochs, "batch": a.batch, "lr": a.lr,
              "train": [Path(f).name for f in a.train], "train_images": len(dataset),
              "scale_aug": a.scale_aug, "scale_p": a.scale_p, "colour_p": a.colour_p,
              "teachers": [checkpoint_name(t) for t in a.teacher],
              "distill_weight": a.distill_weight if teachers else 0.0}
    log(f"ExtentPVT training, {time.strftime('%Y-%m-%d %H:%M')}")
    log(json.dumps(config))

    model.train()
    step = 0
    for epoch in range(1, a.epochs + 1):
        lr = cosine_lr(epoch, a.epochs, a.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        losses, t0 = [], time.time()
        for batch in loader:
            images0 = batch["image"].to(a.device)
            masks0 = batch["mask"].to(a.device)
            for rate in SCALES:
                optimizer.zero_grad()
                side = int(round(a.size * rate / 32) * 32)
                if rate != 1:
                    images = F.interpolate(images0, size=(side, side), mode="bilinear", align_corners=True)
                    masks = F.interpolate(masks0, size=(side, side), mode="bilinear", align_corners=True)
                else:
                    images, masks = images0, masks0
                if a.scale_aug != "none":
                    images, masks = scale_augment(images, masks, p=a.scale_p, direction=a.scale_aug)
                if a.colour_p > 0:
                    images = colour_augment(images, p=a.colour_p)
                maps = model(images)
                loss = sum(structure_loss(m, masks) for m in maps)
                if teachers:
                    target = predict_probability(teachers, images).clamp(1e-6, 1 - 1e-6)
                    loss = loss + a.distill_weight * distillation_loss(model.segmentation(maps), target)
                loss.backward()
                clamp_gradients(optimizer, 0.5)
                optimizer.step()
                average.update(model)
                if rate == 1:
                    losses.append(loss.item())
                step += 1
                if a.max_steps and step >= a.max_steps:
                    break
            if a.max_steps and step >= a.max_steps:
                break
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        log(f"epoch {epoch}/{a.epochs}  loss {mean_loss:.4f}  lr {lr:.2e}  {time.time() - t0:.0f} s")
        torch.save({"model": average.state_dict(), "config": {**config, "epoch": epoch}}, out / "model.pth")
        if a.max_steps and step >= a.max_steps:
            break
    log(f"saved {out / 'model.pth'}")


if __name__ == "__main__":
    main()
