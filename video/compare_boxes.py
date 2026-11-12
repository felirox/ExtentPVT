# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Paired comparison of two models on box-level video detection (evaluate_boxes.py outputs, one file per seed).

    python video/compare_boxes.py --reference results/boxes_extentpvt_s{1,2,3}.csv \\
        --candidate results/boxes_extentpvt_v_s{1,2,3}.csv

Seeds are paired in the order given. The primary endpoint of the paper is the detection of boxes of
histology-confirmed diminutive polyps (5 mm or less, histology other than "NO POLYP"); its 95 % interval comes from a
bootstrap that resamples polyps (10,000 draws, the same draw for every seed). False positives per frame are compared
with a bootstrap over videos.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

SELECTIONS = {
    "diminutive polyps, histology-confirmed": lambda b: (b.size_mm <= 5) & (b.histology != "NO POLYP"),
    "boxes under 1 % of the frame": lambda b: (b.box_extent < 1) & (b.histology != "NO POLYP"),
    "all polyps, histology-confirmed": lambda b: b.histology != "NO POLYP",
}


def load(files: list[str]) -> list[pd.DataFrame]:
    return [pd.read_csv(f, dtype={"polyp": str}) for f in files]


def detection(ref: list[pd.DataFrame], cand: list[pd.DataFrame], select, draws: int, rng) -> dict:
    polyps, sums = None, []
    for r, c in zip(ref, cand):
        r, c = (d[d.polyp != "frame"].assign(detected=lambda x: x.detected.astype(bool)) for d in (r, c))
        key = ["video", "frame", "polyp"]
        j = r[select(r)][key + ["detected"]].merge(c[key + ["detected"]], on=key, suffixes=("_r", "_c"))
        g = j.groupby("polyp").agg(r=("detected_r", "sum"), c=("detected_c", "sum"), n=("detected_r", "size"))
        polyps = g.index if polyps is None else polyps.union(g.index)
        sums.append(g)
    R, C, N = (np.stack([s.reindex(polyps, fill_value=0)[k].to_numpy(float) for s in sums]) for k in ("r", "c", "n"))

    def stat(w):
        n = (N * w).sum(1)
        return float(np.mean(((C - R) * w).sum(1) / n)), float(np.mean((R * w).sum(1) / n)), \
            float(np.mean((C * w).sum(1) / n))

    diff, ref_rate, cand_rate = stat(np.ones(len(polyps)))
    boot = [stat(np.bincount(rng.integers(0, len(polyps), len(polyps)), minlength=len(polyps)))[0]
            for _ in range(draws)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"reference": 100 * ref_rate, "candidate": 100 * cand_rate, "difference": 100 * diff,
            "low": 100 * low, "high": 100 * high, "polyps": len(polyps)}


def false_positives(ref: list[pd.DataFrame], cand: list[pd.DataFrame], draws: int, rng) -> dict:
    key = ["video", "frame"]
    parts = []
    for r, c in zip(ref, cand):
        r, c = r[r.polyp == "frame"], c[c.polyp == "frame"]
        parts.append(r[key + ["false_positives"]].merge(c[key + ["false_positives"]], on=key, suffixes=("_r", "_c")))
    per_video = pd.concat(parts).groupby("video").agg(r=("false_positives_r", "sum"), c=("false_positives_c", "sum"),
                                                      n=("false_positives_r", "size"))
    R, C, N = (per_video[k].to_numpy(float) for k in ("r", "c", "n"))
    boot = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, len(N), len(N)), minlength=len(N))
        boot.append(((C - R) * w).sum() / (N * w).sum())
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"reference": R.sum() / N.sum(), "candidate": C.sum() / N.sum(), "difference": (C - R).sum() / N.sum(),
            "low": float(low), "high": float(high), "videos": len(N)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", nargs="+", required=True)
    ap.add_argument("--candidate", nargs="+", required=True)
    ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if len(a.reference) != len(a.candidate):
        raise SystemExit("give one file per seed for both models")
    rng = np.random.default_rng(a.seed)
    ref, cand = load(a.reference), load(a.candidate)
    for name, select in SELECTIONS.items():
        r = detection(ref, cand, select, a.draws, rng)
        print(f"{name}: {r['reference']:.1f} -> {r['candidate']:.1f} % detected, {r['difference']:+.1f} points "
              f"[{r['low']:+.1f}, {r['high']:+.1f}] ({r['polyps']} polyps)")
    r = false_positives(ref, cand, a.draws, rng)
    print(f"false positives per frame: {r['reference']:.2f} -> {r['candidate']:.2f}, {r['difference']:+.2f} "
          f"[{r['low']:+.2f}, {r['high']:+.2f}] ({r['videos']} videos)")


if __name__ == "__main__":
    main()
