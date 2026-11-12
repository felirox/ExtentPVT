# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Training losses."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def structure_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The structure loss of PraNet and Polyp-PVT: binary cross-entropy plus an IoU loss whose pixels are weighted
    up near the lesion boundary (a 31-pixel average-pooling band).

    As in the released code of both methods, the cross-entropy term is the plain mean over pixels. Their line
    `F.binary_cross_entropy_with_logits(pred, mask, reduce='none')` passes the legacy `reduce` argument, which
    resolves to a mean, so the boundary weights act through the IoU term only. Training ExtentPVT used that
    behaviour, and it is kept here."""
    weight = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    bce = F.binary_cross_entropy_with_logits(logits, mask)
    prob = torch.sigmoid(logits)
    inter = (prob * mask * weight).sum(dim=(2, 3))
    union = ((prob + mask) * weight).sum(dim=(2, 3))
    iou = 1 - (inter + 1) / (union - inter + 1)
    return bce + iou.mean()


def distillation_loss(student_logits: torch.Tensor, teacher_prob: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy between the student's segmentation and the teachers' mean probability."""
    return F.binary_cross_entropy_with_logits(student_logits, teacher_prob)
