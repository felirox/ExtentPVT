#!/usr/bin/env bash
# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#
# Download the trained models of the paper into checkpoints/ (about 100 MB each).
#
#   bash scripts/get_checkpoints.sh                  # all 13 files
#   bash scripts/get_checkpoints.sh extentpvt_s1     # one file
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL=https://github.com/felirox/ExtentPVT/releases/download/v1.0
mkdir -p "$ROOT/checkpoints"

names=("$@")
if [ ${#names[@]} -eq 0 ]; then
    names=(extentpvt_s{1..5} extentpvt_v_s{1..3} polyp_pvt_s{1..5})
fi
for name in "${names[@]}"; do
    out="$ROOT/checkpoints/$name.pth"
    [ -f "$out" ] || curl -L --fail -o "$out" "$URL/$name.pth"
done
(cd "$ROOT/checkpoints" && sha256sum --check --ignore-missing "$ROOT/scripts/checkpoints.sha256")
