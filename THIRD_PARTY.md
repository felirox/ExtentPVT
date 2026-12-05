# Third-party software and data

ExtentPVT uses a network, pretrained weights and datasets released by others. Their code and data are not copied into
this repository, and the root license does not replace their terms.

| Project | Use in ExtentPVT | Integration | Terms |
| --- | --- | --- | --- |
| [Polyp-PVT](https://github.com/DengPingFan/Polyp-PVT) | The architecture on which ExtentPVT and ExtentPVT-V build | Pinned checkout (commit `cd71fbf`) created by `scripts/setup.sh`; imported by `extentpvt/network.py` | The repository has no license file; its code is used from the authors' repository and is not redistributed here |
| [PVT](https://github.com/whai362/PVT) | ImageNet weights of the PVTv2-b2 encoder (`pvt_v2_b2.pth`) | Downloaded by `scripts/setup.sh` | [Apache License 2.0](https://github.com/whai362/PVT/blob/v2/LICENSE) |
| [timm](https://github.com/huggingface/pytorch-image-models) | Layers of the PVTv2-b2 encoder | Python dependency | Apache License 2.0 |

## Datasets

The images and masks of the datasets below are not redistributed. `tools/` and `video/` read them from the original
releases. Each dataset has its own license and terms of use, which users must read and follow.

| Dataset | Use | Source |
| --- | --- | --- |
| Kvasir-SEG (Jha et al., 2020) | Training | https://datasets.simula.no/kvasir-seg/ |
| PolypGen (Ali et al., 2023) | Training (C1, C2) and held-out test (C3, C5, C6) | https://www.synapse.org/#!Synapse:syn45200214 |
| REAL-Colon (Biffi et al., 2024) | Training (002, 003) and held-out test (001, 004) | https://doi.org/10.25452/figshare.plus.22202866 |
| KUMC, in PolypsSet (Li et al., 2021) | Training | https://doi.org/10.7910/DVN/FCBUOR |

`data/splits/` lists frames by file name only. The split of Kvasir-SEG is the public split of MedCLIPSeg (Koleilat et
al., 2026).

## Trained models

The checkpoints in the release were trained on the datasets above and are provided for noncommercial research under
the root license; the terms of the training data apply in addition. ExtentPVT-V was trained on frames from
REAL-Colon, which its authors distribute under CC BY-NC-SA 4.0.

## Video

`media/extentpvt_video.mp4` shows frames from Kvasir-SEG, PolypGen, BKAI-IGH (Lan et al., 2021)
and REAL-Colon; its excerpt `media/extentpvt_core.gif` shows frames from the first three. The REAL-Colon frames are distributed under CC BY-NC-SA 4.0 and are credited in the video. The video is
not covered by the software license.
