# VeriPixel — Image Forgery Localization

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abhishekkamble12/VeriPixel/blob/main/notebook.ipynb)
[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/abhishekkamble12/VeriPixel/blob/main/notebook.ipynb)

VeriPixel is an end-to-end PyTorch image manipulation localization project featuring a **leakage-free CASIA 2.0 training pipeline**, **pixel-level evaluation tools (IoU, Pixel F1, ROC-AUC)**, and a **Streamlit web application** with built-in Error Level Analysis (ELA) visualization.

> **Current Model Honesty Note:** The trained checkpoint currently included locally (`models/casia2_best_checkpoint.pth`) is the **3-channel RGB `Unet` (`resnet34`) baseline (`256×256`)** trained on CASIA 2.0 tampered pairs (`Test IoU: 0.2704`, `Test Pixel F1: 0.3218`). In this mode, the ELA map is computed in the UI for visual forensic inspection only. A full **6-channel RGB + ELA `UnetPlusPlus` (`efficientnet-b3`, `384×384`)** training pipeline is implemented in `scripts/train.py` and ready for GPU training and ablation.

---

## Results & Benchmark Summary

### CASIA 2.0 Grouped-Split Experiments (`seed=42`, 0 group overlap)

| Model | Input | Resolution | Loss | CASIA2 Test IoU | CASIA2 Test Pixel F1 | Pixel AUC | Authentic FPR |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`Unet` (`resnet34`)** *(current checkpoint)* | 3-ch RGB | `256×256` | `0.5 BCE + 0.5 Dice` | **0.2704** *(731 Tp)* | **0.3218** *(731 Tp)* | — | *Pending `Au` split* |
| **`UnetPlusPlus` (`efficientnet-b3`)** | 6-ch RGB + ELA | `384×384` | `0.5 Focal + 0.5 Dice` | *Pending GPU run* | *Pending GPU run* | *Pending GPU run* | *Pending GPU run* |
| **Cross-Dataset (Columbia / COVERAGE)** | Best checkpoint | `—` | Zero-shot eval | *Pending GPU run* | *Pending GPU run* | *Pending GPU run* | *Pending GPU run* |

### Included 4-Sample Real CASIA 2.0 Verification (`demo_images/`)

Running `scripts/evaluate_folder.py --folder demo_images/samples --mask-dir demo_images/masks` on the 4 real CASIA2 sample pairs gives:
- **Mean IoU:** `0.3528` | **Mean Pixel F1:** `0.4129` | **Mean Pixel ROC-AUC:** `0.8899`

![Demo Predictions and Failures](assets/demo_results.png)

---

## Training Curves & Unseen Test Analysis

### Baseline Training Curves (`Unet` + `resnet34`, 15 epochs)

![Training Curves](assets/training_curves.png)

### Qualitative Unseen Test Results & Honest Failure Cases (`731` CASIA2 Test Images)

![Unseen Test Predictions](assets/test_predictions.png)

**What works vs. where the 3-channel RGB baseline fails:**
- **Strong detections:** Distinct object splices with lighting/boundary contrast (`Test #197` IoU `0.833`, `Test #286` IoU `0.651`, `Test #683` IoU `0.642`, demo `nat00033_cha00086_11502` IoU `0.807` / F1 `0.893`).
- **Failure Mode 1 — Small or scattered edits:** Multi-petal or tiny regions lose spatial detail at `256×256` (`demo` `pla00035_pla00033_10997` IoU `0.000`, `Test #522` IoU `0.000`, `Test #579` dark boundary IoU `0.000`).
- **Failure Mode 2 — Same-source copy-move:** Blended texture from the same photograph (`demo` `pla00077_pla00077_11212` IoU `0.004`, `Test #598` IoU `0.000`) lacks strong RGB semantic boundaries.
- **Failure Mode 3 — Smooth-region false alarms:** Because v1 trained solely on `CASIA2/Tp` without authentic (`Au`) zero-mask negatives, smooth textures (e.g., sky/paintings in `Test #522` and `Test #433`) can trigger false positives. Including `Au` images via `--au-dir` in `scripts/prepare_splits.py` directly addresses this.

---

## Project Structure

```text
VeriPixel/
├── assets/
│   ├── demo_results.png         # 4-sample CASIA2 prediction & failure comparison
│   ├── test_predictions.png     # 8 unseen CASIA2 test-set predictions
│   └── training_curves.png      # Baseline loss, IoU, and F1 curves
├── core/
│   ├── __init__.py
│   ├── inference.py             # compute_ela, preprocess_image, weights_only=True TamperDetector
│   ├── dataset.py, metrics.py, splits.py, training.py
│   └── runs.py                  # run folders, runs_index.csv, run cards, best_model promotion
├── demo_images/
│   ├── samples/                 # 4 real CASIA2 sample images
│   └── masks/                   # Matching *_gt.png ground-truth binary masks
├── models/
│   ├── casia2_best_checkpoint.pth  # Local weights (git-ignored)
│   └── README.md                # Checkpoint schema & Hugging Face Hub auto-download guide
├── notebook.ipynb               # Self-contained Colab/Kaggle/local training & evaluation notebook
├── notebooks/
│   └── casia2_experiments.ipynb # Original Colab exploration notebook
├── scripts/
│   ├── prepare_splits.py        # Leakage-free Union-Find grouped train/val/test CSV builder
│   ├── train.py                 # Seeded PyTorch trainer (3ch RGB or 6ch RGB+ELA) + threshold tuning
│   └── evaluate_folder.py       # CLI evaluator: IoU/F1/ROC-AUC (with GT) & flagged-area stats
├── tests/
│   ├── test_inference.py        # Pytest suite (ELA, shapes, weights_only security, mock inference, AUC)
│   ├── test_splits.py           # Grouped split balance and filename-correction tests
│   └── test_runs.py             # Run index, run card, checkpoint layout, and best-model promotion
├── app.py                       # Streamlit web application
├── requirements.txt             # Pinned Python dependencies
├── .gitignore
└── README.md
```

---


## Run the notebook

The root notebook [`notebook.ipynb`](notebook.ipynb) is the recommended end-to-end workflow. It runs top to bottom on **Google Colab**, **Kaggle**, and locally, and imports the shared modules in `core/`.

- **Colab:** open the notebook, enable a GPU, and add Colab Secrets `KAGGLE_USERNAME` and `KAGGLE_KEY` so CASIA 2.0 can be downloaded. Google Drive is mounted and outputs go under `MyDrive/VeriPixel/`.
- **Kaggle:** import the notebook, attach the [casia dataset](https://www.kaggle.com/datasets/sophatvathana/casia-dataset), and enable a GPU and internet (internet is needed to clone the ground-truth masks). Outputs go under `/kaggle/working/VeriPixel/`, and the finished run folder is zipped into `/kaggle/working/` for download.
- **Local:** run `jupyter notebook notebook.ipynb`, or set `VERIPIXEL_DATA_ROOT` to a folder containing `CASIA2/Tp`, `CASIA2/Au`, and the `*_gt.png` masks. Outputs go under `./outputs/VeriPixel/`.
- **Smoke test:** set `SMOKE_TEST = True` or `VERIPIXEL_SMOKE_TEST=1` for a one-epoch run on a tiny subset. Smoke runs use a `_smoke` suffix and are never promoted to `best_model/`.
- **Resume:** set `RESUME_FROM` (or `VERIPIXEL_RESUME`) to `checkpoints/last.pth`, the older `last_checkpoint.pth`, or the run folder.

```text
VeriPixel/
  runs_index.csv
  runs/2027-01-01_1530_ela/
    README.md
    config.json
    history.json
    checkpoints/best.pth, last.pth
    metrics/   # test_metrics.json, test_per_image.csv, threshold_tuning.json, split_report.json
    plots/     # sample_grid, training_curves, best_worst_predictions, single_image_demo
    splits/    # train/val/test/metadata csv
  best_model/  # best.pth, model_card.md, metrics.json — updated only when a run beats the current test IoU
```

`scripts/train.py --run-dir` writes the same layout. The Streamlit app loads `models/casia2_best_checkpoint.pth`, a run folder, `checkpoints/best.pth`, or `best_model/best.pth`.

The earlier exploration notebook remains at [`notebooks/casia2_experiments.ipynb`](notebooks/casia2_experiments.ipynb).

## Setup

### macOS / Linux

```zsh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Getting Weights & Running the App

1. **Place weights locally** at `models/casia2_best_checkpoint.pth`, copy a promoted `outputs/VeriPixel/best_model/best.pth`, **or** set `VERIPIXEL_HF_REPO=<username>/<repo>` so `TamperDetector` auto-downloads the file via `huggingface_hub`.
2. **Launch Streamlit:**
   ```bash
   streamlit run app.py
   ```
3. Open `http://localhost:8501`, upload an image (`.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`) **or select one of the built-in CASIA2 samples** in the sidebar to view ground-truth comparison alongside ELA, probability heatmap, overlay, and downloadable PNG exports.

---

## Reproducible Training & Evaluation

### 1. Build Leakage-Free Grouped Splits (`Tp` + `Au`)

`scripts/prepare_splits.py` uses Union-Find connected components across CASIA2 source/target tokens (`Tp_*` and optional `Au_*`) so derived forgeries and their original source photos never split across train, val, and test:

```bash
python scripts/prepare_splits.py \
  --tp-dir path/to/CASIA2/Tp \
  --mask-dir path/to/CASIA2.0_Groundtruth \
  --au-dir path/to/CASIA2/Au \
  --out-dir data/splits \
  --seed 42
```

### 2. Train Baseline (`3-ch RGB`) or Upgraded (`6-ch RGB + ELA`)

```bash
# Upgraded 6-channel RGB + ELA UnetPlusPlus (efficientnet-b3 @ 384x384)
python scripts/train.py \
  --train-csv data/splits/train.csv \
  --val-csv data/splits/val.csv \
  --test-csv data/splits/test.csv \
  --arch unetplusplus \
  --encoder efficientnet-b3 \
  --in-channels 6 \
  --img-size 384 \
  --loss focal_dice \
  --epochs 25 \
  --batch-size 8 \
  --seed 42 \
  --out models/casia2_best_checkpoint.pth \
  --run-dir outputs/VeriPixel/runs/2027-01-01_1530_ela
```

### 3. Evaluate With Ground Truth (`IoU`, `Pixel F1`, `ROC-AUC`)

```bash
# Evaluate the included 4 real CASIA2 sample pairs
python scripts/evaluate_folder.py \
  --folder demo_images/samples \
  --mask-dir demo_images/masks

# Or evaluate a full test CSV (including Authentic FPR if Au samples are present)
python scripts/evaluate_folder.py --csv data/splits/test.csv --limit 0
```

### 4. Run Unit & Security Tests

```bash
pytest -v
```

Tests verify `compute_ela` bounds, missing-checkpoint handling, `torch.load(..., weights_only=True)` rejection of unsafe pickle payloads, `(1, 6, 384, 384)` preprocessing & normalization, mock 3-ch & 6-ch inference, `compute_pixel_auc`, grouped splits, and the run index / run card / best-model promotion helpers.

---

## Technical Limitations & Deployment Notes

- **When ELA fails:** ELA highlights differences in JPEG compression quantization residuals. It provides little signal on uncompressed PNGs, heavily recompressed images (such as WhatsApp/social media uploads), or splices saved at matching quality.
- **Resizing trade-off:** Resizing inputs to `256×256` or `384×384` smooths high-frequency `8×8` DCT block artifacts and sensor noise; `compute_ela` runs at native resolution prior to resizing to preserve residual edges before downsampling.
- **Security:** All checkpoints are loaded strictly via `torch.load(..., weights_only=True)`.
- **Hugging Face Spaces / Docker:** Set `VERIPIXEL_HF_REPO` in Space variables/secrets and launch with:
  ```bash
  streamlit run app.py --server.address 0.0.0.0 --server.port 7860
  ```
