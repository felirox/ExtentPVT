# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Lesion extent, size bands, size coverage and the scores reported by size (Section 2 of the paper).

The extent of a lesion is the percentage of the frame that its mask covers (Eq. 1). The ten size bands hold equal
numbers of lesions in the original test splits of Kvasir-SEG, BKAI-IGH, CVC-ClinicDB, CVC-300 and CVC-ColonDB (681
lesions). Band 1 is open below and band 10 open above, so every extent falls in a band. Small lesions are those under
1 %, the wider small range is bands 1-2 (under about 2 %), and mid-size lesions are bands 3-8 (about 2 to 12 %).
"""
from __future__ import annotations

import numpy as np

# Interior edges between the ten bands, in % of the frame.
BAND_EDGES = (1.0752613240418119, 1.964459930313589, 2.72404181184669, 3.423693379790941, 4.38285175879397,
              5.703484320557491, 8.15993031358885, 11.555085358796296, 19.353107344632768)
SMALL = 1.0                    # % of the frame
MISSED_BELOW = 0.10            # a lesion with Dice below 0.10 counts as missed


def extent(mask: np.ndarray) -> float:
    """Eq. 1: the share of the frame covered by a binary (or soft) mask, in %."""
    return 100.0 * float(np.asarray(mask, dtype=np.float64).mean())


def band(e) -> np.ndarray:
    """Size band (1-10) of one or more extents in %."""
    return np.digitize(np.asarray(e, dtype=np.float64), BAND_EDGES, right=False) + 1


def size_groups(e) -> dict[str, np.ndarray]:
    """Boolean selections used in the paper for an array of extents in %."""
    e = np.asarray(e, dtype=np.float64)
    b = band(e)
    return {"under 1 %": e < SMALL, "bands 1-2 (under 2 %)": b <= 2, "mid-size (bands 3-8)": (b >= 3) & (b <= 8),
            "all": np.ones(e.shape, bool)}


def dice(reference: np.ndarray, prediction: np.ndarray) -> float:
    """Dice similarity coefficient of two binary masks of the same shape (1 when both are empty)."""
    reference, prediction = reference.astype(bool), prediction.astype(bool)
    total = int(reference.sum()) + int(prediction.sum())
    return 1.0 if total == 0 else 2.0 * float(np.logical_and(reference, prediction).sum()) / total


def coverage(extents, low: float, high: float, weights=None) -> float:
    """Eq. 2 for one band [low, high): the (weighted) share of samples whose extent lies in it. Samples without a
    lesion (extent 0) never count as small."""
    e = np.asarray(extents, dtype=np.float64)
    w = np.ones_like(e) if weights is None else np.asarray(weights, dtype=np.float64)
    inside = (e > 0) & (e >= low) & (e < high)
    return float((w * inside).sum() / w.sum())


def band_coverage(extents, weights=None) -> np.ndarray:
    """Coverage of each of the ten bands, plus the under-1 % range as the last entry."""
    lows = (0.0,) + BAND_EDGES
    highs = BAND_EDGES + (np.inf,)
    out = [coverage(extents, lo, hi, weights) for lo, hi in zip(lows, highs)]
    return np.array(out + [coverage(extents, 0.0, SMALL, weights)])
