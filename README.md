# Image Forgery Localization (`tamper-locator`)

A PyTorch image manipulation localization application featuring an interactive **Streamlit** web interface and a **CLI batch folder evaluator**. It computes Error Level Analysis (ELA) maps, runs pixel-level segmentation inference, and produces probability heatmaps, binary masks, and blended tampering overlays.

---

## Features

- **Automatic Checkpoint Detection (`core/inference.py`)**:
  - **6-channel RGB + ELA metadata checkpoint**: `segmentation_models_pytorch.UnetPlusPlus` (default `efficientnet-b3`, reading `model_state_dict`, `encoder_name`, `in_channels`, `img_size`, `ela_quality`, `best_threshold`, `mean`, `std`).
  - **3-channel raw `state_dict` (`OrderedDict`) checkpoint**: Automatically infers architecture (`Unet` vs. `UnetPlusPlus`), ResNet/EfficientNet encoder backbone (`resnet18`, `resnet34`, `resnet50`, `resnet101`, `efficientnet-b3`), and `in_channels` (`3` or `6`), stripping DDP `module.` prefixes if present.
- **Interactive Streamlit UI (`app.py`)**:
  - Upload `.jpg`, `.jpeg`, `.png`, `.tif`, or `.tiff` images (with automatic EXIF orientation handling via `ImageOps.exif_transpose`).
  - Real-time threshold and alert-area sliders, model info inspector, metrics summary, 4-panel visual comparison, and one-click PNG downloads for the overlay and binary mask.
- **Batch CLI Evaluator (`scripts/evaluate_folder.py`)**:
  - Recursively scans image folders to compute false-positive and flagged-area statistics (`Count`, `Mean flagged %`, `Median flagged %`, `> 1%`, and `> 5%` rates).
- **Ready-to-Run Demo Images (`demo_images/`)**:
  - Includes calibrated authentic and spliced/tampered JPEG samples (`authentic_demo.jpg` and `tampered_demo.jpg`) for immediate testing.

---

## Project Structure

```text
Casia_project/
├── core/
│   ├── __init__.py           # Public exports from core.inference
│   └── inference.py          # compute_ela, preprocess_image, TamperDetector
├── demo_images/
│   ├── authentic_demo.jpg    # Single-compressed authentic sample
│   └── tampered_demo.jpg     # Spliced & recompressed forgery sample
├── models/
│   ├── casia2_best_checkpoint.pth  # Trained PyTorch weights (git-ignored)
│   └── README.md             # Checkpoint placement & schema reference
├── scripts/
│   └── evaluate_folder.py    # CLI batch folder evaluator
├── tests/
│   └── test_inference.py     # Pytest smoke & preprocessing tests
├── app.py                    # Streamlit web application
├── requirements.txt          # Python dependencies
├── .gitignore                # Ignores .venv/, __pycache__/, *.pyc, *.pth, .pytest_cache/
└── README.md
```

---

## Setup & Installation

### 1. Create & Activate a Virtual Environment

**macOS / Linux:**

```zsh
python3 -m venv .venv
source .venv/bin/activate
```

*(On macOS, Homebrew and python.org install `python3` rather than unversioned `python`; once `.venv` is activated, both `python` and `pip` work inside the virtual environment.)*

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

Installed packages (`requirements.txt`): `streamlit`, `torch`, `torchvision`, `segmentation-models-pytorch`, `opencv-python-headless`, `pillow`, `numpy`, `pytest`.

### 3. Place the Model Checkpoint

Ensure your trained checkpoint exists at:

```text
models/casia2_best_checkpoint.pth
```

If the checkpoint file is missing when launching `app.py`, the app displays a friendly `st.error` banner with instructions instead of crashing. See [models/README.md](models/README.md) for supported checkpoint schemas.

---

## Running the Application

### Launch the Streamlit Web App

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

#### Streamlit Controls & Outputs

| Component | Details |
| :--- | :--- |
| **Detection Threshold** (Sidebar) | Slider `0.10`–`0.90` (step `0.05`, defaults to checkpoint `best_threshold`) |
| **Min Flagged Area (%) for Alert** (Sidebar) | Slider `0.5`–`10.0` (step `0.5`, default `1.5%`) |
| **Model Info** (Sidebar Expander) | Displays `Architecture`, `Encoder`, `Input Channels`, `Image Size`, and `Device` (`cpu`/`cuda`) |
| **Verdict Banner** | Red `st.error` (*Potential Manipulation Detected*) if `forged_pct >= min_area_pct`, else green `st.success` (*Likely Authentic / Low-Confidence Artifact*) |
| **Metrics Row** | `Resolution`, `Flagged Area (%)`, `Max Confidence`, `Active Threshold` |
| **4-Column Visualization** | `Original Image`, `ELA Map`, `Probability Heatmap` (`COLORMAP_JET`), `Detected Overlay` (45% red / 55% original on flagged pixels) |
| **Downloads** | `<name>_overlay.png` and `<name>_mask.png` (`0`/`255` binary PNG) |

---

## Quick Test with Included Demo Images

Two sample images are provided in `demo_images/`:

- `demo_images/authentic_demo.jpg` — clean single-compressed JPEG
- `demo_images/tampered_demo.jpg` — spliced patch recompressed at lower JPEG quality (`quality=55`) before saving

Upload both inside the Streamlit app at `http://localhost:8501`, or run the CLI evaluator on `demo_images/`:

```bash
python scripts/evaluate_folder.py --folder demo_images
```

Verified output with the current 3-channel `Unet` (`resnet34`) checkpoint:
- `authentic_demo.jpg`: `0.07%` flagged (`max_prob: 0.610`)
- `tampered_demo.jpg`: `6.61%` flagged (`max_prob: 1.000`, `0.994` mean probability inside the spliced region vs. `0.004` outside)
- Folder summary: `Count: 2`, `Mean flagged %: 3.34%`, `Median flagged %: 3.34%`, `Images > 1% flagged: 50.00%`, `Images > 5% flagged: 50.00%`

---

## Batch Folder Evaluation (`scripts/evaluate_folder.py`)

Evaluate a directory of authentic phone photos, recompressed web images, or tampered samples:

```bash
python scripts/evaluate_folder.py \
  --folder path/to/images \
  --ckpt models/casia2_best_checkpoint.pth \
  --limit 200
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--folder` | *(required)* | Root directory scanned recursively for `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff` |
| `--ckpt` | `models/casia2_best_checkpoint.pth` | Path to model checkpoint |
| `--threshold` | `None` (uses `best_threshold`) | Override pixel probability threshold |
| `--limit` | `200` | Max sorted images to evaluate (`<= 0` evaluates all) |

---

## Model & Preprocessing Contract (`core/inference.py`)

### Pipeline

1. **Error Level Analysis (`compute_ela`)**: Resaves the RGB image to an in-memory JPEG buffer at `quality=90`, computes `np.abs(rgb - recompressed) * 15.0`, clips to `[0, 255]`, and returns `uint8`.
2. **Preprocessing (`preprocess_image`)**:
   - Resizes RGB (and ELA when `in_channels == 6`) to `(img_size, img_size)` (`384 × 384` default) via bilinear interpolation.
   - Normalizes RGB channels with ImageNet `mean=[0.485, 0.456, 0.406]` and `std=[0.229, 0.224, 0.225]`.
   - Scales ELA channels to `[0.0, 1.0]` and stacks channel-wise into `(1, 6, H, W)` when `in_channels == 6` (or `(1, 3, H, W)` for 3-channel checkpoints).
3. **Inference (`TamperDetector.predict`)**:
   - Selects `cuda` if available, else `cpu`.
   - Applies `torch.sigmoid(model(x))` under `torch.no_grad()` and resizes the probability map back to the original `(width, height)`.
   - Thresholds probabilities into a `0`/`1` binary mask, computes `forged_pct = mask.mean() * 100.0`, and blends a 45% red / 55% original overlay on masked pixels.

### Python API Example

```python
import numpy as np
from PIL import Image, ImageOps
from core.inference import TamperDetector

detector = TamperDetector("models/casia2_best_checkpoint.pth")
rgb_np = np.asarray(ImageOps.exif_transpose(Image.open("demo_images/tampered_demo.jpg")).convert("RGB"))
result = detector.predict(rgb_np, threshold=0.5)

print(result["forged_pct"], result["max_prob"], result["mean_prob"])
# Result keys: {"ela", "prob_map", "mask", "overlay", "forged_pct", "max_prob", "mean_prob"}
```

---

## Testing (`pytest`)

Run the unit and smoke test suite (does not require `models/casia2_best_checkpoint.pth` to be present):

```bash
pytest -v
```

Covered tests in `tests/test_inference.py`:
- `test_compute_ela_contract` — verifies `uint8` dtype, `(H, W, 3)` shape, and `[0, 255]` bounds.
- `test_missing_checkpoint_raises_file_not_found` — confirms clear `FileNotFoundError` guidance when `.pth` is missing.
- `test_preprocessing_6ch_shape_and_normalization` — verifies `(1, 6, 384, 384)` `float32` tensor output, RGB ImageNet normalization, and `[0, 1]` ELA scaling.
- `test_detector_loads_6ch_unetpp_dict_checkpoint` — end-to-end mock inference for 6-channel `UnetPlusPlus` (`efficientnet-b3`) metadata dict checkpoints.
- `test_detector_loads_3ch_raw_unet_checkpoint` — end-to-end mock inference for 3-channel raw `Unet` (`resnet34`) `state_dict` checkpoints.

---

## Deployment & Troubleshooting

- **Headless / Docker Launch**:
  ```bash
  streamlit run app.py --server.address 0.0.0.0 --server.port 8501
  ```
  Mount or copy `models/casia2_best_checkpoint.pth` into the container image or volume (`*.pth` files are excluded by `.gitignore`).
- **Downloading Checkpoints with `gdown`**:
  If downloading from Google Drive fails due to permissions or rate limits, ensure `models/` exists first (`mkdir -p models`) and pass browser cookies via `gdown --cookies-from-browser chrome "<drive_url>" -O models/casia2_best_checkpoint.pth` (or download manually via browser and move into `models/`).
- **Interpreting Results on Real-World Photos**:
  - Heavy recompression (e.g., WhatsApp, social media downloads) or unusually smooth, featureless synthetic images can increase false-positive scores; adjust **Detection Threshold** and **Min Flagged Area (%)** in the sidebar or benchmark authentic batches with `scripts/evaluate_folder.py`.
