# VeriPixel — Image Forgery Localization

Locate manipulated regions in a photograph with a leakage-aware CASIA 2.0 PyTorch pipeline, pixel-level metrics, and a Streamlit demo.

[![CI](https://github.com/abhishekkamble12/VeriPixel/actions/workflows/ci.yml/badge.svg)](https://github.com/abhishekkamble12/VeriPixel/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abhishekkamble12/VeriPixel/blob/main/notebook.ipynb)
[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/abhishekkamble12/VeriPixel/blob/main/notebook.ipynb)

VeriPixel trains a segmentation model to predict a tamper mask, evaluates IoU / pixel F1 / ROC-AUC, and serves the checkpoint in a Streamlit app with Error Level Analysis (ELA) for visual inspection.

> **Honesty note.** The 3-channel RGB `Unet` (`resnet34`, `256×256`) baseline previously scored **test IoU 0.2704** and **test pixel F1 0.3218** on **731** CASIA 2.0 test images from the old pipeline. Those figures are historical. The current grouped-split pipeline (authentic images, native-resolution metrics, validation-tuned threshold) is implemented and smoke-tested, but a full Colab/Kaggle GPU re-run is still pending. No new full-dataset numbers are claimed here.

---

## Pipeline

```mermaid
flowchart LR
    A[CASIA 2.0 Tp / Au] --> B[Match *_gt.png masks]
    M[namtpham/casia2groundtruth] --> B
    B --> C[Union-Find source groups]
    C --> D[Train / val / test CSVs]
    D --> E[RGB or RGB+ELA dataset]
    E --> F[Train U-Net / U-Net++]
    F --> G[Tune threshold on val]
    G --> H[Native-resolution test metrics]
    H --> I[Run folder + best_model]
    I --> J[Streamlit / CLI / Docker]
```

1. Discover `CASIA2/Tp`, `CASIA2/Au`, and `*_gt.png` masks.
2. Group images that share a source photograph so they never leak across splits.
3. Train a 3-channel RGB baseline or a 6-channel RGB+ELA model.
4. Tune the decision threshold on validation data, then score the held-out test split at native resolution.
5. Write a tidy run folder and optionally inspect the checkpoint in Streamlit.

---

## Results

Only numbers already present in this repository are shown. Each row names its source and sample size.

| Source | Sample | IoU | Pixel F1 | Pixel ROC-AUC |
| :--- | :--- | :---: | :---: | :---: |
| Old 3-ch RGB `Unet`/`resnet34` pipeline | 731 CASIA 2.0 test images | **0.2704** | **0.3218** | — |
| `scripts/evaluate_folder.py` on `demo_images/` | 4 real CASIA 2.0 pairs | 0.3528 | 0.4129 | 0.8899 |
| Current grouped-split pipeline | Full CASIA 2.0 test split | *Pending full Colab run* | *Pending full Colab run* | *Pending full Colab run* |
| 6-ch RGB+ELA `UnetPlusPlus` | Full CASIA 2.0 test split | *Pending full Colab run* | *Pending full Colab run* | *Pending full Colab run* |

The 4-sample demo is a UI check, not a benchmark. The 731-image row is the old pipeline's reported test score.

![Demo Predictions and Failures](assets/demo_results.png)

### Baseline training curves (`Unet` + `resnet34`, 15 epochs, old pipeline)

![Training Curves](assets/training_curves.png)

### Qualitative unseen test results (731 CASIA 2.0 test images, old pipeline)

![Unseen Test Predictions](assets/test_predictions.png)

**What the RGB baseline gets right and wrong (from the existing README analysis):**
- Distinct splices with lighting or boundary contrast can score well (`Test #197` IoU `0.833`, demo `nat00033_cha00086_11502` IoU `0.807` / F1 `0.893`).
- Small or scattered edits lose detail at `256×256` (`pla00035_pla00033_10997` IoU `0.000`).
- Same-source copy-move is hard (`pla00077_pla00077_11212` IoU `0.004`).
- Training without authentic negatives encourages false positives on smooth regions. The current split builder includes `Au` images when they are present.

---

## Quickstart

### Notebook (Colab / Kaggle / local)

The root [`notebook.ipynb`](notebook.ipynb) is the recommended end-to-end workflow.

- **Colab:** open the notebook, enable a GPU (*Runtime → Change runtime type → GPU*), choose smoke test vs full training, then *Runtime → Run all*. The public CASIA dataset downloads without a Kaggle account. Drive mounts at `MyDrive/VeriPixel/`.
- **Optional Kaggle credentials:** only if a download is refused. On Kaggle, click **Generate New Token** at [kaggle.com/settings/api](https://www.kaggle.com/settings/api) and add Colab Secret `KAGGLE_API_TOKEN`. Legacy `KAGGLE_USERNAME` / `KAGGLE_KEY` still work. Credentials are never printed or saved by the notebook.
- **Kaggle:** attach [casia dataset](https://www.kaggle.com/datasets/sophatvathana/casia-dataset), enable GPU and internet (needed to clone the mask repository). Outputs go to `/kaggle/working/VeriPixel/`.
- **Local:** `jupyter notebook notebook.ipynb`, or set `VERIPIXEL_DATA_ROOT` to a folder with `CASIA2/Tp`, `CASIA2/Au`, and `*_gt.png` masks.
- **Smoke test:** `SMOKE_TEST = True` or `VERIPIXEL_SMOKE_TEST=1`. CI generates a tiny synthetic CASIA-like set with `scripts/make_synthetic_data.py`.

### CLI

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu  # optional CPU wheels
pip install -r requirements.txt

python scripts/prepare_splits.py \
  --tp-dir path/to/CASIA2/Tp \
  --mask-dir path/to/CASIA2.0_Groundtruth \
  --au-dir path/to/CASIA2/Au \
  --out-dir data/splits \
  --seed 42

python scripts/train.py \
  --train-csv data/splits/train.csv \
  --val-csv data/splits/val.csv \
  --test-csv data/splits/test.csv \
  --arch unet --encoder resnet34 --in-channels 3 --img-size 256 \
  --loss bce_dice --epochs 15 --seed 42

python scripts/evaluate_folder.py \
  --folder demo_images/samples \
  --mask-dir demo_images/masks
```

### Streamlit

```bash
# Place weights at models/casia2_best_checkpoint.pth, or set VERIPIXEL_HF_REPO
streamlit run app.py
```

Open `http://localhost:8501`, upload an image or pick a built-in CASIA 2.0 sample.

### Docker

```bash
docker build -t veripixel .
docker run --rm -p 8501:8501 \
  -v "$PWD/models:/app/models" \
  veripixel
```

Mount a checkpoint into `/app/models/casia2_best_checkpoint.pth`, or pass `-e VERIPIXEL_HF_REPO=<user>/<repo>`.

---

## Results layout

Each run writes:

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

- **Colab:** `/content/drive/MyDrive/VeriPixel/`
- **Kaggle:** `/kaggle/working/VeriPixel/` (the finished run is also zipped)
- **Local / CLI:** `./outputs/VeriPixel/`

Smoke runs use a `_smoke` suffix and are never promoted to `best_model/`. Resume from `checkpoints/last.pth`, the older `last_checkpoint.pth`, or the run folder.

The Streamlit app loads `models/casia2_best_checkpoint.pth`, a run folder, `checkpoints/best.pth`, or `best_model/best.pth`.

---

## Project structure

```text
VeriPixel/
├── app.py                       # Streamlit demo
├── assets/                      # README figures from the old pipeline
├── core/
│   ├── data_setup.py            # clone / public CASIA download / mask-extraction helpers
│   ├── dataset.py               # CSV segmentation dataset (3-ch or 6-ch)
│   ├── images.py                # EXIF-aware RGB loading shared by train and serve
│   ├── inference.py             # ELA, preprocess, TamperDetector
│   ├── metrics.py               # IoU, F1, tie-aware ROC-AUC
│   ├── runs.py                  # run folders, index, promotion
│   ├── splits.py                # CASIA discovery and grouped splits
│   └── training.py              # train, threshold tune, evaluate
├── demo_images/                 # 4 real CASIA 2.0 sample pairs
├── models/                      # checkpoint notes + MODEL_CARD.md
├── notebook.ipynb               # Colab / Kaggle / local workflow
├── notebooks/casia2_experiments.ipynb
├── scripts/
│   ├── prepare_splits.py
│   ├── train.py
│   ├── evaluate_folder.py
│   ├── make_synthetic_data.py   # tiny CASIA-like set for smoke tests
│   └── run_notebook_smoke.py
├── tests/
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

---

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
python scripts/make_synthetic_data.py --out data/synthetic_casia
VERIPIXEL_SMOKE_TEST=1 VERIPIXEL_DATA_ROOT=data/synthetic_casia VERIPIXEL_SKIP_INSTALL=1 \
  python scripts/run_notebook_smoke.py --data-root data/synthetic_casia
```

GitHub Actions runs Ruff, pytest, and the notebook smoke test on Python 3.10 and 3.11 with CPU PyTorch.

---

## Citation and acknowledgements

Please cite this repository and the datasets it depends on. Machine-readable metadata is in [`CITATION.cff`](CITATION.cff).

- Dong, Wang, and Tan. *CASIA Image Tampering Detection Evaluation Database.* IEEE ChinaSIP, 2013.
- Pham, Lee, Kwon, and Park. *Hybrid Image-Retrieval Method for Image-Splicing Validation.* Symmetry, 2019. Masks: [namtpham/casia2groundtruth](https://github.com/namtpham/casia2groundtruth).

**CASIA 2.0 images and ground-truth masks are not redistributed in this repository.** Download them from the original hosts and follow those terms. The four files in `demo_images/` are included only so the Streamlit demo and CLI evaluator can run without the full dataset.

---

## Limitations

- ELA is weak on PNG, heavy recompression, and matching JPEG quality.
- Resize to `256×256` / `384×384` drops small edits and high-frequency traces.
- This is a portfolio / research demo, not a forensic or legal tool. See [`models/MODEL_CARD.md`](models/MODEL_CARD.md).
- Checkpoints load with `torch.load(..., weights_only=True)`.

## Roadmap

- Full Colab/Kaggle GPU run of the grouped-split baseline and the 6-channel RGB+ELA model, then publish those metrics here.
- Optional Hugging Face Spaces demo (needs the owner's Hugging Face account and a hosted checkpoint).
- Cross-dataset zero-shot evaluation on Columbia / COVERAGE once the new checkpoint exists.
- Stronger copy-move cues (for example noise residuals) as an ablation, reported only after a real run.

The earlier exploration notebook remains at [`notebooks/casia2_experiments.ipynb`](notebooks/casia2_experiments.ipynb).
