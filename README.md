# ExtentPVT

[![License: PolyForm Noncommercial](https://img.shields.io/badge/license-PolyForm_Noncommercial-blue)](LICENSE)

Code for *ExtentPVT: Lesion-Size Coverage as a Correctable Determinant of Cross-Centre Generalisation in Polyp
Segmentation* (MIDL 2027, under review).

Polyp segmentation networks are usually trained on a single public dataset and often lose accuracy on external
datasets, recorded from other patients with other equipment. The paper shows that this loss also depends on a largely
overlooked factor, the sizes of the lesions in the training data. In Kvasir-SEG, one of the most widely used training
sets, only 0.5 % of the masks cover less than 1 % of the frame, compared with 32 % in ETIS-Larib and 6 to 21 % at
three centres of PolypGen. On an external dataset, five networks trained on Kvasir-SEG scored 33.7 to 44.4 Dice points
lower on these small lesions than on mid-size ones, and controlled changes to the training data tie this drop to the
missing sizes.

ExtentPVT builds on the architecture of Polyp-PVT and restores the missing sizes during training, with frames from two
other PolypGen centres, random zoom out and in, and random colour. Because these additions act only on the training
data, ExtentPVT adds no inference cost. ExtentPVT-V extends the training data with colonoscopy video frames that are
annotated only with boxes: ExtentPVT turns each box into an outline, and a distillation loss keeps the new model close
to its teachers.

## Video

[![The core of the supplementary video](media/extentpvt_core.gif)](https://github.com/felirox/ExtentPVT/raw/main/media/extentpvt_video.mp4)

*The core of the supplementary video in one minute: the size gap, the small-lesion drop, the removal test, ExtentPVT
and its held-out results. Click it to download the full video (4 min 23 s).*

## Results

At three PolypGen centres held out from all training and development (C3, C5 and C6; 709 frames), ExtentPVT
substantially outperformed Polyp-PVT trained on Kvasir-SEG under the same protocol. Each model was trained with five
seeds, and a lesion counts as missed when its Dice is below 10.

| Lesions | Frames | Polyp-PVT Dice | ExtentPVT Dice | Polyp-PVT missed | ExtentPVT missed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Under 1 % of the frame | 77 | 45.1 | **64.0** | 24.9 % | **13.0 %** |
| Under 2 % of the frame | 155 | 59.1 | **72.4** | 15.9 % | **8.0 %** |
| Mid-size (about 2 to 12 %) | 391 | 86.2 | **87.5** | 1.4 % | 1.6 % |
| All | 709 | 81.3 | **85.1** | 4.6 % | **3.0 %** |

On colonoscopy video from two REAL-Colon centres held out from training (001 and 004; 30 histology-confirmed
diminutive polyps, three seeds), ExtentPVT-V detected 68.5 % of the boxes of these polyps, against 65.2 % for
ExtentPVT (+3.3 points, 95 % CI [+0.2, +6.7]), and reduced false-positive regions on frames showing a polyp from 0.85
to 0.57 per frame.

The gain held on two further test sets, each tested once with its analysis fixed in advance. In both, the size audit
of the masks had forecast the small-lesion drop before any model was run:

| Test set | Lesions under 2 % | Polyp-PVT Dice | ExtentPVT Dice | Difference (95 % CI) |
| --- | ---: | ---: | ---: | ---: |
| FAR-POLYP-SEG (455 patients, unrelated to all training data) | 121 | 64.7 | **71.1** | +6.4 [+3.0, +10.0] |
| Polyp-Box-Seg (1,145 images, a public set that none of our models had used) | 285 | 48.9 | **59.3** | +10.4 [+7.0, +14.3] |

On Polyp-Box-Seg, the share of missed small lesions fell from 25.4 % to 16.1 %. In the same test, 138 KUMC video
frames of small lesions, labelled only by the ellipse inscribed in each box, outperformed 138 frames of mid-size
lesions by +3.8 [+2.3, +5.4] points on lesions under 2 %, and box ellipses on the PolypGen small-lesion frames achieved
68 % of the gain of their masks. A box per lesion is therefore enough to add the missing sizes
(`video/make_pseudo_masks.py --ellipse-only`).

## Contents

| Path | Contents |
| --- | --- |
| `extentpvt/` | The network, data loading, scale and colour augmentation, losses, lesion extent and size coverage |
| `train.py` | Training of ExtentPVT, ExtentPVT-V and the Polyp-PVT comparison |
| `predict.py` | Segmentation of a folder of images |
| `evaluate.py`, `compare.py` | Dice and missed lesions by lesion size; paired comparison of two models with a bootstrap over seeds and image clusters |
| `size_audit.py` | The size audit: coverage of each size band in a training set and in target data (masks, or boxes only with `--target-boxes`), and the gap between them |
| `video/` | REAL-Colon and KUMC frame selection, the box-to-outline labelling for ExtentPVT-V (or box ellipses with `--ellipse-only`, no model needed), and box-level detection on video |
| `tools/` | Preparation of Kvasir-SEG and PolypGen in the splits used in the paper |
| `data/splits/` | The frame lists of these splits (names only) |
| `scripts/` | Setup, checkpoint download and the full training and evaluation sequence of the paper |
| `media/` | The supplementary video |

Dataset images are not included. The scripts read them from the original releases.

## Installation

```bash
git clone https://github.com/felirox/ExtentPVT.git
cd ExtentPVT
python -m venv .venv && source .venv/bin/activate
pip install -e .
bash scripts/setup.sh        # Polyp-PVT at the commit used here, and the ImageNet weights of PVTv2-b2
```

Training needs one CUDA GPU with about 16 GB of memory. On an NVIDIA RTX 5000 Ada, ExtentPVT trains in about 20
minutes; ExtentPVT-V, with nearly three times as many images and two teachers, takes a few hours. The
code was tested with Python 3.13 and PyTorch 2 on Linux.

## Data

Each dataset folder holds `images/` and `masks/`, with an image and its mask sharing a file name stem.

| Dataset | Source | Preparation |
| --- | --- | --- |
| Kvasir-SEG | [Simula](https://datasets.simula.no/kvasir-seg/) | `python tools/prepare_kvasir.py --kvasir path/to/Kvasir-SEG` |
| PolypGen | [Synapse](https://www.synapse.org/#!Synapse:syn45200214) (`PolypGen2021_MultiCenterData_v3.zip`) | `python tools/prepare_polypgen.py --zip PolypGen2021_MultiCenterData_v3.zip` |
| REAL-Colon | [figshare](https://doi.org/10.25452/figshare.plus.22202866) | downloaded by `video/harvest_realcolon.py` |
| KUMC | [Harvard Dataverse](https://doi.org/10.7910/DVN/FCBUOR) (`PolypsSet.zip`) | `python video/harvest_kumc.py --zip PolypsSet.zip --out data/kumc_harvest` |

Kvasir-SEG is used in the 800/100/100 split of MedCLIPSeg. From PolypGen, centres C1 and C2 supply 497 training
frames and C3, C5 and C6 are held out; frames that duplicate an image of another public polyp dataset are left out.

## Training

ExtentPVT, and Polyp-PVT trained on Kvasir-SEG alone for comparison:

```bash
python train.py --train data/kvasir_train data/polypgen_c1c2 --out runs/extentpvt_s1 --seed 1
python train.py --train data/kvasir_train --scale-aug none --colour-p 0 --out runs/polyp_pvt_s1 --seed 1
```

Both use the same protocol: 352-pixel input, three training scales (0.75, 1 and 1.25), rotation within 20 degrees,
20 epochs at batch size 16, Adam with a cosine learning rate from 1e-4, and an exponential moving average of the
weights, which is the model that is saved. ExtentPVT adds the PolypGen frames, scale augmentation (zoom out or in by a
factor from [0.35, 1], with probability 0.5) and colour augmentation (probability 0.5).

ExtentPVT-V. The video frames are chosen from the annotations, labelled by ExtentPVT (seed 1), and used to train a
REAL-Colon model, which is the second teacher:

```bash
python video/harvest_realcolon.py --cohorts 002 003 --out data/realcolon_harvest
python video/make_pseudo_masks.py --harvest data/realcolon_harvest --checkpoint runs/extentpvt_s1/model.pth \
    --out data/realcolon_train --keep-every 3
python video/make_pseudo_masks.py --harvest data/kumc_harvest --checkpoint runs/extentpvt_s1/model.pth \
    --out data/kumc_train --box-fill-limit 0.95

python train.py --train data/kvasir_train data/polypgen_c1c2 data/realcolon_train --out runs/realcolon_s1 --seed 1
python train.py --train data/kvasir_train data/polypgen_c1c2 data/realcolon_train data/kumc_train \
    --teacher runs/extentpvt_s1/model.pth --teacher runs/realcolon_s1/model.pth --out runs/extentpvt_v_s1 --seed 1
```

The pseudo-masks of REAL-Colon (691 frames, 86 polyps) and KUMC (1,644 frames) come from ExtentPVT's prediction
inside each box enlarged by 10 %. Where the prediction covers less than 15 % of the box, and for KUMC also where it
fills more than 95 % of it, the ellipse inscribed in the box is used instead.
`scripts/reproduce.sh` runs every training and evaluation of the paper in order.

## Evaluation

```bash
python evaluate.py --data data/polypgen_c3c5c6 --checkpoint runs/extentpvt_s{1,2,3,4,5}/model.pth \
    --out results/extentpvt_polypgen.csv
python evaluate.py --data data/polypgen_c3c5c6 --checkpoint runs/polyp_pvt_s{1,2,3,4,5}/model.pth \
    --out results/polyp_pvt_polypgen.csv
python compare.py results/extentpvt_polypgen.csv results/polyp_pvt_polypgen.csv \
    --clusters data/polypgen_c3c5c6/clusters.csv
```

`evaluate.py` prints Dice and the share of missed lesions by size; `compare.py` gives the difference between two
models with a 95 % bootstrap interval over seeds and clusters of near-duplicate frames.

To check a setup, score the released checkpoints on the Kvasir-SEG test split written by `tools/prepare_kvasir.py`:

```bash
python evaluate.py --data data/kvasir_test --checkpoint checkpoints/extentpvt_s{1,2,3,4,5}.pth
```

ExtentPVT and Polyp-PVT both reach a Dice of 93.1 over the 100 images.
The two models differ on small lesions at other centres, not on held-out images of their own training centre.

For video, `video/evaluate_boxes.py` counts a box as detected when the prediction covers at least 10 % of it and
counts every predicted region that touches no box as a false positive; `video/compare_boxes.py` compares two models
on the boxes of histology-confirmed diminutive polyps:

```bash
python video/harvest_realcolon.py --cohorts 001 004 --out data/realcolon_test
python video/evaluate_boxes.py --harvest data/realcolon_test --checkpoint runs/extentpvt_v_s1/model.pth \
    --out results/boxes_extentpvt_v_s1.csv
```

## Size audit

The size audit needs only the labels, masks or boxes. It compares the lesion sizes of a training set with those of
data from the centre where the model will be used:

```bash
python size_audit.py --train data/kvasir_train --target data/polypgen_c3c5c6
python size_audit.py --train data/kvasir_train --target data/polypgen_c3c5c6 --scale-aug random
python size_audit.py --train data/kvasir_train --target-boxes target_boxes.csv --box-area ellipse
```

For each of the ten size bands of the paper it prints the coverage of the training set, the coverage of the target
data and the gap between them. A positive gap marks sizes that the target data has and the training set lacks. With
`--scale-aug`, the training masks are passed through the training augmentation, which shows how far an augmentation
closes the gap before any model is trained. For Kvasir-SEG, random zoom raises the share of training samples with a
lesion under 1 % of the frame from 0.5 % to about 2.6 %.

Target data labelled with boxes only goes in as a CSV with one row per box (`frame,width,height,x0,y0,x1,y1`; the frame
column is optional and adds up the boxes of one frame). Read the boxes as their inscribed ellipses (`--box-area
ellipse`): on eight sets with masks used in the paper, the share of frames under 1 % read this way from tight boxes
stayed within 1.7 points of the share read from the masks, whereas box area gave about half of it on CVC-ColonDB (6.1
against 11.8 %). The audit also prints the target's share under 1 % with a 95 % interval. About 100 frames spread over
many procedures are enough to tell a centre like BKAI-x (10.6 % under 1 %) from one like Kvasir-SEG; frames from a few
procedures can mislead, because small lesions cluster by procedure.

## Checkpoints

The trained models are attached to the [release](https://github.com/felirox/ExtentPVT/releases/tag/v1.0) and are
downloaded by `bash scripts/get_checkpoints.sh` into `checkpoints/`:

| Model | Files | Training data |
| --- | --- | --- |
| ExtentPVT | `extentpvt_s1.pth` to `extentpvt_s5.pth` | Kvasir-SEG, PolypGen C1 and C2 |
| ExtentPVT-V | `extentpvt_v_s1.pth` to `extentpvt_v_s3.pth` | as ExtentPVT, plus REAL-Colon 002 and 003 and KUMC video frames |
| Polyp-PVT (for comparison) | `polyp_pvt_s1.pth` to `polyp_pvt_s5.pth` | Kvasir-SEG |

```bash
python predict.py --checkpoint checkpoints/extentpvt_s1.pth --images path/to/images --out predictions
```

## Citation

```bibtex
@article{nataraj2027extentpvt,
  title   = {{ExtentPVT}: Lesion-Size Coverage as a Correctable Determinant of Cross-Centre Generalisation in Polyp
             Segmentation},
  author  = {Nataraj, Niran and Osakabe, Takugo and Zhang, Zhinan and Kawashima, Kenji},
  journal = {Submitted to Medical Imaging with Deep Learning (MIDL)},
  year    = {2027}
}
```

Please also cite Polyp-PVT (Dong et al., *CAAI Artificial Intelligence Research*, 2023) and the datasets you use.

## License

The code in this repository is released under the [PolyForm Noncommercial License 1.0.0](LICENSE); see
[NOTICE](NOTICE). Polyp-PVT, the PVTv2 weights and the datasets keep their own terms, listed in
[THIRD_PARTY.md](THIRD_PARTY.md). The video shows frames from REAL-Colon, which is distributed under CC BY-NC-SA 4.0,
and from Kvasir-SEG, PolypGen and BKAI-IGH.
