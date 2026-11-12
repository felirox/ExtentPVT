#!/usr/bin/env bash
# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#
# Check out Polyp-PVT at the commit used in the paper and download the ImageNet weights of its PVTv2-b2 encoder.
#
#   bash scripts/setup.sh            # -> third_party/Polyp-PVT and pretrained/pvt_v2_b2.pth
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="${POLYP_PVT_REPO:-$ROOT/third_party/Polyp-PVT}"
WEIGHTS="${PVT_WEIGHTS:-$ROOT/pretrained/pvt_v2_b2.pth}"
COMMIT=cd71fbf9fcd8c32cc0f33699f4e0186073c64dc4

if [ ! -d "$REPO/.git" ]; then
    git clone https://github.com/DengPingFan/Polyp-PVT.git "$REPO"
fi
git -C "$REPO" checkout --quiet "$COMMIT"
echo "Polyp-PVT at $(git -C "$REPO" rev-parse --short HEAD) in $REPO"

if [ ! -f "$WEIGHTS" ]; then
    mkdir -p "$(dirname "$WEIGHTS")"
    curl -L -o "$WEIGHTS" https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b2.pth
fi
echo "PVTv2-b2 weights: $WEIGHTS"
