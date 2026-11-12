# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Download the annotated REAL-Colon frames used for ExtentPVT-V (training) and for its evaluation.

    python video/harvest_realcolon.py --cohorts 002 003 --out data/realcolon_harvest       # training centres
    python video/harvest_realcolon.py --cohorts 001 004 --out data/realcolon_test          # held-out centres

REAL-Colon (Biffi et al., 2024) is distributed on figshare (article 22202866) as one frame archive and one
annotation archive per video. For every polyp, up to 24 evenly spaced annotated frames are chosen (boxes of at least
8 x 8 pixels), from the annotations alone; only those frames are extracted from the frame archive. Writes
<out>/selection/<video>.json ({frame: [[polyp id, xmin, ymin, xmax, ymax], ...]}), <out>/frames/<video>_frames/ and
<out>/lesion_info.csv. The frame archives are large; already downloaded annotation archives in <out>/ann are reused.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ARTICLE = "https://api.figshare.com/v2/articles/22202866"
FRAMES_PER_POLYP, MIN_SIDE = 24, 8


def file_urls() -> dict[str, str]:
    with urllib.request.urlopen(ARTICLE) as r:
        return {f["name"]: f["download_url"] for f in json.load(r)["files"]}


def evenly_spaced(items: list, k: int) -> list:
    if len(items) <= k:
        return list(items)
    return [items[i] for i in sorted({round(j * (len(items) - 1) / (k - 1)) for j in range(k)})]


def select_frames(annotations: Path) -> dict[str, list]:
    """{frame file: boxes} for up to FRAMES_PER_POLYP evenly spaced annotated frames of every polyp."""
    boxes = defaultdict(list)
    frames_of = defaultdict(list)
    with tarfile.open(annotations) as tar:
        for member in tar.getmembers():
            if not member.name.endswith(".xml"):
                continue
            root = ET.parse(tar.extractfile(member)).getroot()
            frame = root.findtext("filename")
            for obj in root.findall("object"):
                b = obj.find("bndbox")
                x0, x1, y0, y1 = (int(float(b.findtext(k))) for k in ("xmin", "xmax", "ymin", "ymax"))
                if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
                    continue
                polyp = obj.findtext("unique_id")
                boxes[frame].append([polyp, x0, y0, x1, y1])
                frames_of[polyp].append((int(frame.rsplit("_", 1)[1].split(".")[0]), frame))
    chosen = set()
    for frames in frames_of.values():
        chosen.update(f for _, f in evenly_spaced(sorted(set(frames)), FRAMES_PER_POLYP))
    return {f: boxes[f] for f in sorted(chosen)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohorts", nargs="+", required=True, help="centres (video name prefixes), e.g. 002 003")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    for sub in ("ann", "selection", "frames"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    urls = file_urls()
    if not (out / "lesion_info.csv").exists():
        urllib.request.urlretrieve(urls["lesion_info.csv"], out / "lesion_info.csv")
    with open(out / "lesion_info.csv") as f:
        videos = sorted({r["unique_video_name"] for r in csv.DictReader(f) if r["unique_video_name"][:3] in a.cohorts})
    for video in videos:
        done = out / "frames" / f"{video}.done"
        if done.exists():
            continue
        ann = out / "ann" / f"{video}_annotations.tar.gz"
        if not ann.exists():
            urllib.request.urlretrieve(urls[f"{video}_annotations.tar.gz"], ann)
        selection = select_frames(ann)
        (out / "selection" / f"{video}.json").write_text(json.dumps({"video": video, "frames": selection}, indent=0))
        members = out / "selection" / f"{video}.members"
        members.write_text("".join(f"{video}_frames/{f}\n" for f in selection))
        # stream the frame archive and keep only the chosen frames
        subprocess.run(f"curl -sL '{urls[f'{video}_frames.tar.gz']}' | tar -xz -C '{out / 'frames'}' "
                       f"-T '{members}' --occurrence=1", shell=True, check=False)
        got = len(list((out / "frames" / f"{video}_frames").glob("*.jpg")))
        done.write_text(f"{got}/{len(selection)}\n")
        print(f"{video}: {got} of {len(selection)} frames", flush=True)


if __name__ == "__main__":
    main()
