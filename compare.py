# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Paired comparison of two models scored by evaluate.py, with a bootstrap over seeds and image clusters.

    python compare.py results/extentpvt_polypgen.csv results/polyp_pvt_polypgen.csv \\
        --clusters data/polypgen_c3c5c6/clusters.csv --lesions "bands 1-2 (under 2 %)"

The checkpoints of the two files are paired in sorted order (seed 1 with seed 1, and so on). Each bootstrap draw
reweights the seeds, resamples the clusters and then the images within each drawn cluster. A cluster groups the
frames of one sequence with their near-duplicates; without --clusters every image is its own cluster. The interval is
the 2.5th to 97.5th percentile of 10,000 draws.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from extentpvt.extent import MISSED_BELOW, size_groups


def matrix(scores: pd.DataFrame, images: list[str], metric: str) -> np.ndarray:
    """[seeds, images] matrix of Dice (0-100) or of missed (0/100)."""
    wide = scores.pivot(index="checkpoint", columns="image", values="dice").sort_index()[images].to_numpy()
    return 100 * wide if metric == "dice" else 100.0 * (wide < MISSED_BELOW)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, draws: int = 10_000, seed: int = 0) -> dict:
    d = a - b
    n_seeds = d.shape[0]
    labels, inverse = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(labels))]
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for i in range(draws):
        per_image = (rng.multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds)) / n_seeds) @ d
        drawn = rng.integers(0, len(labels), len(labels))
        idx = np.concatenate([members[c][rng.integers(0, len(members[c]), len(members[c]))] for c in drawn])
        out[i] = per_image[idx].mean()
    return {"difference": float(d.mean()), "low": float(np.percentile(out, 2.5)),
            "high": float(np.percentile(out, 97.5)), "p": float(2 * min((out <= 0).mean(), (out >= 0).mean())),
            "images": int(d.shape[1]), "clusters": int(len(labels)), "seeds": int(n_seeds)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="per-image scores of model A (evaluate.py --out)")
    ap.add_argument("b", help="per-image scores of model B")
    ap.add_argument("--clusters", default=None, help="CSV with columns image,cluster")
    ap.add_argument("--lesions", default="bands 1-2 (under 2 %)",
                    help="'under 1 %%', 'bands 1-2 (under 2 %%)', 'mid-size (bands 3-8)' or 'all'")
    ap.add_argument("--metric", default="dice", choices=["dice", "missed"])
    ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    A, B = pd.read_csv(a.a), pd.read_csv(a.b)
    if A.checkpoint.nunique() != B.checkpoint.nunique():
        raise SystemExit("the two files must hold the same number of checkpoints (seeds)")
    per_image = A.drop_duplicates("image").set_index("image").extent
    sel = size_groups(per_image.to_numpy())[a.lesions]
    images = sorted(set(per_image.index[sel]) & set(B.image))
    if a.clusters:
        cl = pd.read_csv(a.clusters).set_index("image").cluster
        clusters = cl.reindex(images).to_numpy()
        if pd.isna(clusters).any():
            raise SystemExit("some images have no cluster in --clusters")
    else:
        clusters = np.arange(len(images))
    r = paired_bootstrap(matrix(A, images, a.metric), matrix(B, images, a.metric), clusters, a.draws, a.seed)
    unit = "Dice points" if a.metric == "dice" else "percentage points of missed lesions"
    print(f"{a.lesions}: A - B = {r['difference']:+.1f} {unit}, 95 % CI [{r['low']:+.1f}, {r['high']:+.1f}], "
          f"p = {r['p']:.4f} ({r['images']} images, {r['clusters']} clusters, {r['seeds']} seeds)")


if __name__ == "__main__":
    main()
