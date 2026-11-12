# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Scale and colour augmentation, applied to a batch after it has been resized to the current training scale.

Scale augmentation is what supplies the lesion sizes that a training set lacks. Zooming out by a factor s (resize the
frame to s times its side and pad it back to the original size) multiplies the extent of a lesion by s^2; zooming in
(crop the central square of relative side s and enlarge it) divides it by s^2, up to the size of the frame. ExtentPVT
draws s from U[0.35, 1] and chooses the direction at random, so lesions appear both smaller and larger than in the
data. The fixed directions are the interventions of the paper: "out" moves lesions toward small sizes, "in" away
from them.

Both functions draw their random numbers from Python's `random` module.
"""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from .data import IMAGENET_MEAN, IMAGENET_STD

SCALE_RANGE = (0.35, 1.0)
BRIGHTNESS = CONTRAST = SATURATION = (0.6, 1.4)
HUE = (-0.05, 0.05)
GAMMA = (0.7, 1.5)


def zoom_out(image: torch.Tensor, mask: torch.Tensor, s: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize [C, H, H] tensors to a side of s*H and pad them back to H with zeros. In the normalised image a zero
    is the channel mean."""
    h = image.shape[-1]
    c = max(8, int(round(h * s)))
    before = (h - c) // 2
    after = h - c - before
    image = F.interpolate(image[None], size=(c, c), mode="bilinear", align_corners=True)[0]
    mask = F.interpolate(mask[None], size=(c, c), mode="nearest")[0]
    pad = (before, after, before, after)
    return F.pad(image, pad, value=0.0), F.pad(mask, pad, value=0.0)


def zoom_in(image: torch.Tensor, mask: torch.Tensor, s: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop the central square of side s*H from [C, H, H] tensors and enlarge it back to H."""
    h = image.shape[-1]
    c = max(8, int(round(h * s)))
    t = (h - c) // 2
    image = F.interpolate(image[None, :, t:t + c, t:t + c], size=(h, h), mode="bilinear", align_corners=True)[0]
    mask = F.interpolate(mask[None, :, t:t + c, t:t + c], size=(h, h), mode="nearest")[0]
    return image, mask


def scale_augment(images: torch.Tensor, masks: torch.Tensor, p: float = 0.5, direction: str = "random",
                  scale_range: tuple[float, float] = SCALE_RANGE) -> tuple[torch.Tensor, torch.Tensor]:
    """Zoom each sample of a batch ([B, C, H, H] images, [B, 1, H, H] masks) out or in with probability `p`.

    direction: "random" (ExtentPVT; out or in with equal probability), "out" or "in"."""
    if direction not in ("random", "out", "in"):
        raise ValueError(f"direction must be 'random', 'out' or 'in', got {direction!r}")
    images, masks = images.clone(), masks.clone()
    for i in range(images.shape[0]):
        if random.random() >= p:
            continue
        s = random.uniform(*scale_range)
        if direction == "random":
            zoom = zoom_out if random.random() < 0.5 else zoom_in
        else:
            zoom = zoom_out if direction == "out" else zoom_in
        images[i], masks[i] = zoom(images[i], masks[i], s)
    return images, masks


def colour_augment(images: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    """Photometric augmentation of normalised RGB images, per sample with probability `p`.

    In this order: brightness, contrast and saturation scaled by factors from U[0.6, 1.4], hue shifted by up to 0.05
    of the colour wheel, and gamma from U[0.7, 1.5]. The masks are not touched."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=images.dtype, device=images.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=images.dtype, device=images.device).view(3, 1, 1)
    out = images.clone()
    for i in range(images.shape[0]):
        if random.random() >= p:
            continue
        brightness, contrast = random.uniform(*BRIGHTNESS), random.uniform(*CONTRAST)
        saturation, hue, gamma = random.uniform(*SATURATION), random.uniform(*HUE), random.uniform(*GAMMA)
        x = (images[i] * std + mean).clamp(0.0, 1.0)
        x = TF.adjust_brightness(x, brightness)
        x = TF.adjust_contrast(x, contrast)
        x = TF.adjust_saturation(x, saturation)
        x = TF.adjust_hue(x, hue)
        x = TF.adjust_gamma(x, gamma).clamp(0.0, 1.0)
        out[i] = (x - mean) / std
    return out
