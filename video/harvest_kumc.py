# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Choose and extract the KUMC video frames used to train ExtentPVT-V.

    python video/harvest_kumc.py --zip PolypsSet.zip --out data/kumc_harvest

PolypsSet (Li et al., 2021; Harvard Dataverse doi:10.7910/DVN/FCBUOR) combines several sources; only the 80 videos
recorded at the University of Kansas Medical Center (the `80_Videos_Frames` path in the annotations) are used. Per
sequence, from frames with exactly one box of at least 8 x 8 pixels: if at least 8 boxes cover less than 4 % of the
frame, up to 24 evenly spaced frames are chosen among those, otherwise among all frames. The choice uses the
annotations alone. Writes <out>/selection/<sequence>.json and <out>/frames/<sequence>_frames/ in the layout of
harvest_realcolon.py.
"""
from __future__ import annotations

import argparse
import json
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

FRAMES_PER_SEQUENCE, MIN_SIDE = 24, 8
SMALL_BOX, MIN_SMALL = 4.0, 8          # box extent in % of the frame; small boxes needed to prefer them


def evenly_spaced(items: list, k: int) -> list:
    if len(items) <= k:
        return list(items)
    return [items[i] for i in sorted({round(j * (len(items) - 1) / (k - 1)) for j in range(k)})]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, help="PolypsSet.zip")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    (out / "selection").mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(exist_ok=True)
    archive = zipfile.ZipFile(a.zip)
    names = set(archive.namelist())
    sequences = defaultdict(list)        # sequence -> [(frame number, image member, box, box extent)]
    for member in sorted(n for n in names if "/Annotation/" in n and n.endswith(".xml")):
        root = ET.fromstring(archive.read(member))
        path = root.findtext("path") or ""
        if "/80_Videos_Frames/" not in path:
            continue
        objects = root.findall("object")
        if len(objects) != 1:
            continue
        b = objects[0].find("bndbox")
        x0, y0, x1, y1 = (int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
        if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
            continue
        width, height = float(root.findtext("size/width")), float(root.findtext("size/height"))
        sequence = f"{path.split('/')[-3]}-{root.findtext('folder')}"
        image = member.replace("/Annotation/", "/Image/").replace(".xml", ".jpg")
        sequences[sequence].append((int(Path(root.findtext("filename")).stem), image, [sequence, x0, y0, x1, y1],
                                    100 * (x1 - x0) * (y1 - y0) / (width * height)))
    total = 0
    for sequence, frames in sorted(sequences.items()):
        frames = sorted(frames)
        small = [f for f in frames if f[3] < SMALL_BOX]
        pool = small if len(small) >= MIN_SMALL else frames
        folder = out / "frames" / f"{sequence}_frames"
        folder.mkdir(exist_ok=True)
        selection = {}
        for number, image, box, _ in evenly_spaced(pool, FRAMES_PER_SEQUENCE):
            if image not in names:
                continue
            frame = f"{sequence}_{number:05d}.jpg"
            (folder / frame).write_bytes(archive.read(image))
            selection[frame] = [box]
        (out / "selection" / f"{sequence}.json").write_text(json.dumps({"video": sequence, "frames": selection},
                                                                       indent=0))
        (out / "frames" / f"{sequence}.done").write_text(f"{len(selection)}\n")
        total += len(selection)
    print(f"{len(sequences)} sequences, {total} frames")


if __name__ == "__main__":
    main()
