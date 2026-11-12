# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Image folders, the training loader and the test-time preprocessing.

A dataset folder holds `images/` and `masks/`; an image and its mask share a file stem (`cju0qkwl35piu0993l0dewei2.jpg`
and `cju0qkwl35piu0993l0dewei2.png`, for example). A mask is binarised at grey level 127.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith("."))


def image_mask_pairs(folder: str | Path) -> list[tuple[Path, Path]]:
    """(image, mask) paths of one dataset folder, matched by file stem."""
    folder = Path(folder)
    masks = {p.stem: p for p in list_images(folder / "masks")}
    pairs, missing = [], []
    for image in list_images(folder / "images"):
        (pairs.append((image, masks[image.stem])) if image.stem in masks else missing.append(image.name))
    if missing:
        raise FileNotFoundError(f"{len(missing)} images in {folder / 'images'} have no mask, e.g. {missing[0]}")
    if not pairs:
        raise FileNotFoundError(f"no images found in {folder / 'images'}")
    return pairs


def read_rgb(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"cannot read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_mask(path: str | Path) -> np.ndarray:
    """A reference mask at its native resolution, as a boolean array."""
    return np.array(Image.open(path).convert("L")) > 127


def to_input(rgb: np.ndarray, size: int = 352) -> torch.Tensor:
    """An RGB frame as the network sees it at test time: resized to size x size and normalised, [3, size, size]."""
    if rgb.shape[:2] != (size, size):
        rgb = cv2.resize(rgb, (size, size))
    return TF.normalize(TF.to_tensor(rgb), IMAGENET_MEAN, IMAGENET_STD)


class TrainingSet(Dataset):
    """The union of one or more dataset folders, in path order.

    Each sample is resized to `size` (bilinear for the image, nearest for the mask) and rotated, with probability
    0.5, by a whole-degree angle drawn from [-20, 20]. Scale and colour augmentation act later, on the batch
    (`extentpvt.augment`)."""

    def __init__(self, folders: list[str | Path], size: int = 352):
        self.size = int(size)
        self.pairs = sorted((p for folder in folders for p in image_mask_pairs(folder)), key=lambda p: str(p[0]))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        image_path, mask_path = self.pairs[idx]
        image = cv2.resize(read_rgb(image_path), (self.size, self.size))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        mask = (mask >= 127).astype(np.uint8)
        if random.random() > 0.5:
            angle = random.randint(-20, 20)
            image = np.array(Image.fromarray(image).rotate(angle))
            mask = np.array(Image.fromarray(mask).rotate(angle))
        return {"image": TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD),
                "mask": torch.from_numpy(mask.astype(np.float32))[None],
                "name": image_path.name}


class TestSet(Dataset):
    """Images of one folder (with or without masks), preprocessed for inference."""

    def __init__(self, image_folder: str | Path, size: int = 352):
        self.size = int(size)
        self.images = list_images(image_folder)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict:
        rgb = read_rgb(self.images[idx])
        return {"image": to_input(rgb, self.size), "name": self.images[idx].name,
                "height": rgb.shape[0], "width": rgb.shape[1]}
