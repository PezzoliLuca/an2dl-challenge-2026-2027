# Mission: Flying SPAGHETTI: galaxy morphology classification

Team **Overfitting Society**'s solution to the image classification challenge of the
*Artificial Neural Networks and Deep Learning* (AN2DL) course at Politecnico di Milano,
A.Y. 2026/27.

Our final submission is an ensemble of three CNNs and two vision transformers, trained
with class-balanced pseudo-labels of the test set.

| Leaderboard | Weighted F1 | Rank |
|---|:-:|:-:|
| Public | 0.8801 | 29th |
| **Private (final)** | **0.8809** | **28th** |

📄 **[Read the report (PDF)](report/report.pdf)**

## The challenge

The task is to sort telescope images of galaxies into ten morphology classes, each named
after a pasta shape:

| Label | Class | Morphology |
|:-:|---|---|
| 0 | Spaghetti alla rinfusa | tangled, irregular |
| 1 | Gemelli | two close galaxies |
| 2 | Gnocchi | round, smooth |
| 3 | Ravioli | round-ish, smooth-ish |
| 4 | Penne | smooth, cigar-shaped |
| 5 | Fusilli con la sbarra | barred spiral |
| 6 | Fusilli stretti | tightly wound spiral |
| 7 | Riccioli | loose spiral |
| 8 | Linguine | thin, edge-on disk |
| 9 | Lasagna | edge-on disk with a central bulge |

There are 4,328 labelled training images and 14,736 test images, all 256×256 RGB.
Submissions are scored by weighted F1. The challenge description warned that the archive
couldn't be fully trusted, and the data shows it in three ways:

- **Corrupted training data.** 332 images have alien faces pasted in, one frame is blank,
  and 996 are altered copies of other training galaxies: a brighter sky and a label swapped
  to a similar class, such as Gnocchi ↔ Ravioli.
- **Class imbalance.** Gnocchi has 744 images, Penne only 83.
- **Train–test shift.** Compared with the training set, 18% of the test images have a
  stronger green/magenta tint and 29% are smoother, as if blurred.

## Our approach

1. **Cleaning.** We kept 2,993 of the 4,328 training images. The alien faces and the blank
   frame were removed with simple pixel statistics. We found the altered copies by matching
   the background stars around each galaxy, which stay in place when brightness and noise
   change. For each pair we kept the original.
2. **Validation that looks like the test set.** We use five fixed folds, stratified by
   class and grouped by sky field. Every model is scored on three versions of the
   validation images: *clean*, *shifted* (colour, brightness and blur changes that
   approximate the test shift) and *harsh*. Decisions were based mainly on the shifted
   score.
3. **Experiments.** We worked in small steps (E01–E09), starting from a single
   EfficientNet-B0. Each step kept only the changes that improved most folds:

| Step | Main change | Shifted F1 (CV) | Public LB |
|---|---|:-:|:-:|
| E01 | EfficientNet-B0 baseline, rotations and flips only | 0.762 | 0.7763 |
| E02 | Photometric augmentation + sky correction, 8-view TTA | 0.793 | 0.8020 |
| E03 | Ensemble of four backbone families | 0.835 | 0.8328 |
| E04–E05 | AdamW + cosine + layer-wise LRs; test-calibrated augmentation; grayscale model | 0.849¹ | – |
| E06–E07 | Class-balanced pseudo-labelling (Stage A teacher → Stage B students) | 0.860 | 0.8727 |
| E08 | 16-view TTA, DINOv2 ViT-L/14 as fourth member (B4) | 0.867 | 0.8778 |
| **E09** | **EVA-02-L/14 as fifth member (B5, final)** | **0.871** | **0.8801** (private 0.8809) |

<sub>¹ ResNeXt-50 on folds 0–1 only.</sub>

The final ensemble (B5) averages, with equal weights, ConvNeXt-Base (RGB),
EfficientNetV2-M (grayscale), ResNeXt-101 (RGB), DINOv2 ViT-L/14 and EVA-02-L/14. Each
member is predicted under 16 rotated and flipped views. Three changes gave most of the
gain: test-calibrated augmentation, ensembles of different families and class-balanced
pseudo-labelling. Mixup, unfrozen batch normalization and a second round of
pseudo-labelling didn't help. Spaghetti alla rinfusa stayed the hardest class (F1 0.58).

![Grad-CAM and attention maps of the five final models](report/fig_gradcam_B5.jpg)
<sub>Grad-CAM (CNNs, EVA-02) and `[CLS]` attention (DINOv2) on fold-0 validation images:
all five models look at the galaxy, not at the background.</sub>

## Repository structure

```
notebooks/             the 12 notebooks we submitted, to run in numerical order
outputs/shared/        cleaned manifests, folds and galaxy_data.py (written by notebook 02)
report/                LaTeX source of the report and the compiled report.pdf
```

| # | Notebook | Content |
|---|---|---|
| 01 | `01_data_exploration` | Class imbalance, train vs test statistics, audit of corrupted, duplicate and intruder images |
| 02 | `02_data_preprocessing` | Cleaned training set, the five sky-grouped folds, the `clean`/`shifted` validation views and `galaxy_data.py` |
| 03 | `03_E01_baseline_benchmark` | EfficientNet-B0 baseline, 5-fold CV |
| 04 | `04_E02_photometric_augmentation` | Augmentation against the train–test shift; TTA |
| 05 | `05_E03_backbone_families` | Eight backbones under one recipe; first ensembles |
| 06 | `06_E04_fine_tuning_and_resolution` | Fine-tuning recipe ablations (ResNeXt-50, folds 0–1) |
| 07 | `07_E05_test_calibrated_augmentation` | Test-calibrated augmentation, Mixup, grayscale input; the `harsh` validation view |
| 08 | `08_E06_first_pseudo_labels` | First pseudo-labelling experiment (DenseNet-121) |
| 09 | `09_E07_pseudo_labelling_stageA_stageB` | Stage A (5 CNNs) → teacher ensemble → Stage B (3 CNNs with class-balanced pseudo-labels) |
| 10 | `10_E08_tta16_and_dinov2` | 16-view TTA; DINOv2 ViT-L as fourth member (B4) |
| 11 | `11_E09_eva02_fifth_member` | EVA-02-L as fifth member (B5): writes the final submission |
| 12 | `12_where_the_final_ensemble_looks` | Grad-CAM / attention maps of the five final members |

All notebooks are committed already executed, with their outputs.

## Running the notebooks

- **Data.** The competition dataset isn't included. Put it in `Data/` (or `data/`) at the
  project root, with `train/`, `test/`, `train.csv` and `sample_submission.csv`. The
  notebooks find the project root on their own.
- **Environment.** Python 3.12 with PyTorch 2.15 and torchvision 0.29, scikit-learn,
  pandas, matplotlib and seaborn. Notebooks 10–12 also need `timm` 1.0.31, either in
  the environment or in a `pylib/` folder at the project root.
- **Order.** Notebook 02 writes `outputs/shared/`, which every later notebook imports.
  Notebooks 03 → 04 → 05 and 09 → 10 → 11 → 12 build on each other. Notebooks 06–08
  depend only on 02.
- **Flags.** `QUICK_RUN = True` runs one fold for one epoch on a few batches, to check
  that every cell works. `RESUME = True` reloads folds that were already trained from
  `outputs/` instead of training them again. Some notebooks were last run this way, so
  their logs show reloading.
- **Compute.** Most runs used an A100 (40 GB, or a 20 GB MIG slice) on the university's
  Slurm cluster, so some cells refer to its paths. Notebooks 09–11 train ViT-L models at
  392–448 px and aren't practical without a large GPU.
- Seeds are fixed (`SEED = 42`, plus a fixed offset per model and fold).

## Team

| Member | Main experiments |
|---|---|
| Luca Pezzoli | E01–E02, ResNet family (E03), E06–E07 |
| Diana Bonalumi | DenseNet family (E03), E04–E05, E08–E09 |
| Alex Hathaway | E01–E02, EfficientNet family (E03), E06–E07 |
| Asli Pektekin | ConvNeXt family (E03), E04–E05, E08–E09 |

All four of us worked on the data exploration, the pre-processing and the report.
