# AN2DL 2026–27 Image Classification Challenge: codebase

Twelve notebooks, meant to be read and executed **in numerical order**. The final submission (public LB 0.8801) is written by notebook 11.

| # | Notebook | Content |
|---|---|---|
| 01 | `01_data_exploration` | Class imbalance, train vs test statistics, audit of corrupted, duplicate and intruder images |
| 02 | `02_data_preprocessing` | Cleaned training set, the five shared sky-grouped folds, the `clean`/`shifted` validation views, and `galaxy_data.py`|
| 03 | `03_E01_baseline_benchmark` | EfficientNet-B0 baseline, 5-fold CV |
| 04 | `04_E02_photometric_augmentation` | Augmentation against the train–test shift; TTA |
| 05 | `05_E03_backbone_families` | Eight backbones under one recipe; first ensembles |
| 06 | `06_E04_fine_tuning_and_resolution` | Fine-tuning recipe ablations (ResNeXt-50, folds 0–1) |
| 07 | `07_E05_test_calibrated_augmentation` | Augmentation calibrated on the test images, Mixup, grayscale input; introduces the `harsh` validation view |
| 08 | `08_E06_first_pseudo_labels` | First pseudo-labelling test (DenseNet-121) |
| 09 | `09_E07_pseudo_labelling_stageA_stageB` | Stage A (5 CNNs) → teacher ensemble → Stage B (3 CNNs with class-balanced pseudo-labels) |
| 10 | `10_E08_tta16_and_dinov2` | 16-view TTA; DINOv2 ViT-L as fourth member (B4) |
| 11 | `11_E09_eva02_fifth_member` | EVA-02-L as fifth member (B5) → **`submission_E09_B5_tta16.csv`** |
| 12 | `12_where_the_final_ensemble_looks` | Grad-CAM / attention maps of the five final members (no training) |

## Dependencies between notebooks

- 01 → 02 → all the others: 02 writes `outputs/shared/` (folds, manifests, `galaxy_data.py`), which every experiment imports.
- 09 → 10 → 11 → 12: E08 and E09 reuse the teacher, pseudo-labels and Stage-B models of E07; notebook 12 loads the fold-0 weights saved by E07, E08 and E09.
- 03 → 04 → 05: E02 reuses the E01 models as its baseline (it trains them again if they are missing), and E03 reads EfficientNet-B0 from E02. 06–08 depend only on 02.

## Running

- Expected layout: the dataset in `Data/` (or `data/`) and an `outputs/` folder at the project root. Paths are resolved automatically.
- Environment: Python 3.12, PyTorch 2.15 + torchvision 0.29, scikit-learn, pandas, matplotlib, seaborn. Notebooks 10–12 also need `timm` 1.0.31, installed in `pylib/` at the project root.
- **Saved results.** With `RESUME = True` (or `FORCE_RETRAIN = False` in E04–E05), a notebook reloads the folds already trained from `outputs/` instead of training them again. The training code is always in the notebook. Some notebooks were last executed this way, so their logs show reloading instead of training. `QUICK_RUN = True` runs one fold for one epoch on a few batches, only to check that every cell works.
- Seeds are fixed (`SEED = 42`, plus a fixed offset per model and fold).
