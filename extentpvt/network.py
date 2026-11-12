# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The network of ExtentPVT.

ExtentPVT keeps the network of Polyp-PVT (Dong et al., 2023) unchanged: a PVTv2-b2 encoder, the camouflage
identification module (CIM), the cascaded fusion module (CFM) and the similarity aggregation module (SAM). The class
is imported from the authors' code, which `scripts/setup.sh` checks out into `third_party/Polyp-PVT`; it is not
copied into this repository. The network returns the CFM map and the SAM map, and their sum is the segmentation.
"""
from __future__ import annotations

import contextlib
import os
import sys
import warnings
from pathlib import Path

import torch
import torch.nn as nn

# Polyp-PVT's SAM module calls F.upsample, which recent PyTorch versions flag on every forward pass
warnings.filterwarnings("ignore", message="`nn.functional.upsample` is deprecated")

ROOT = Path(__file__).resolve().parents[1]
POLYP_PVT_REPO = Path(os.environ.get("POLYP_PVT_REPO", ROOT / "third_party" / "Polyp-PVT"))
PVT_WEIGHTS = Path(os.environ.get("PVT_WEIGHTS", ROOT / "pretrained" / "pvt_v2_b2.pth"))


@contextlib.contextmanager
def _polyp_pvt(encoder_weights: Path | None):
    """Import context for Polyp-PVT.

    Polyp-PVT's constructor loads the ImageNet weights of its encoder from './pretrained_pth/pvt_v2_b2.pth',
    relative to the working directory. Inside this context that one call reads `encoder_weights` instead, or
    returns nothing when the weights will come from an ExtentPVT checkpoint anyway."""
    if not (POLYP_PVT_REPO / "lib" / "pvt.py").is_file():
        raise FileNotFoundError(f"Polyp-PVT was not found at {POLYP_PVT_REPO}. Run scripts/setup.sh, "
                                "or point POLYP_PVT_REPO at a checkout.")
    torch_load = torch.load

    def load(f, *args, **kwargs):
        if isinstance(f, (str, Path)) and str(f).replace("\\", "/").endswith("pretrained_pth/pvt_v2_b2.pth"):
            if encoder_weights is None:
                return {}
            return torch_load(str(encoder_weights), map_location="cpu", weights_only=True)
        return torch_load(f, *args, **kwargs)

    sys.path.insert(0, str(POLYP_PVT_REPO))
    torch.load = load
    try:
        yield
    finally:
        torch.load = torch_load
        sys.path.remove(str(POLYP_PVT_REPO))


class ExtentPVTNet(nn.Module):
    """Polyp-PVT. `forward` returns the two deeply supervised maps (P1 from the CFM, P2 from the SAM) as logits at
    the input resolution; `segmentation` adds them, as Polyp-PVT does at test time.

    The input must be square with a side divisible by 32 (352 in training and testing, and 256 and 448 for the
    other two training scales)."""

    def __init__(self, pretrained_encoder: bool = True):
        super().__init__()
        weights = None
        if pretrained_encoder:
            if not PVT_WEIGHTS.is_file():
                raise FileNotFoundError(f"The ImageNet weights of PVTv2-b2 were not found at {PVT_WEIGHTS}. "
                                        "Run scripts/setup.sh, or set PVT_WEIGHTS.")
            weights = PVT_WEIGHTS
        with _polyp_pvt(weights), warnings.catch_warnings():
            # Polyp-PVT imports layers from older timm paths, which recent timm versions flag as deprecated
            warnings.simplefilter("ignore", FutureWarning)
            warnings.simplefilter("ignore", UserWarning)
            from lib.pvt import PolypPVT
            self.net = PolypPVT(channel=32)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.shape[-1] != x.shape[-2] or x.shape[-1] % 32:
            raise ValueError(f"expected a square input with a side divisible by 32, got {tuple(x.shape[-2:])}")
        p1, p2 = self.net(x)
        return p1, p2

    @staticmethod
    def segmentation(maps: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """The segmentation logits: the sum of the CFM and SAM maps."""
        return maps[0] + maps[1]


def checkpoint_name(path: str | Path) -> str:
    """The run a checkpoint belongs to: extentpvt_s1 for runs/extentpvt_s1/model.pth and for
    checkpoints/extentpvt_s1.pth."""
    path = Path(path)
    return path.parent.name if path.name == "model.pth" else path.stem


def load_model(path: str | Path, device: str | torch.device = "cpu") -> tuple[ExtentPVTNet, dict]:
    """An ExtentPVT checkpoint written by train.py, in evaluation mode. Returns the model and its training config."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    model = ExtentPVTNet(pretrained_encoder=False)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device).eval(), dict(ckpt.get("config", {}))


@torch.no_grad()
def predict_probability(models: list[ExtentPVTNet], x: torch.Tensor) -> torch.Tensor:
    """Mean probability of one or more models on a normalised batch, at the input resolution."""
    return sum(torch.sigmoid(m.segmentation(m(x))) for m in models) / len(models)
