"""Streamlit demo for VeriPixel forgery localization."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from core.images import load_rgb_image
from core.inference import TamperDetector
from core.metrics import mask_iou_f1

CKPT_CANDIDATES = (
    Path("models/casia2_best_checkpoint.pth"),
    Path("outputs/VeriPixel/best_model/best.pth"),
    Path("outputs/VeriPixel/best_model"),
)
DEMO_SAMPLES_DIR = Path("demo_images/samples")
DEMO_MASKS_DIR = Path("demo_images/masks")


def resolve_app_checkpoint() -> str:
    """Return the first checkpoint path that exists, else the default models path."""
    for candidate in CKPT_CANDIDATES:
        if candidate.is_file() or candidate.is_dir():
            return str(candidate)
    return str(CKPT_CANDIDATES[0])


CKPT_PATH = resolve_app_checkpoint()

st.set_page_config(
    page_title="VeriPixel — Image Forgery Localization",
    layout="wide",
)

st.title("VeriPixel — Image Forgery Localization")


@st.cache_resource
def load_detector(ckpt_path: str) -> TamperDetector:
    """Load and cache a ``TamperDetector`` for the Streamlit process."""
    return TamperDetector(ckpt_path)


def _array_to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    mode = "L" if arr.ndim == 2 else "RGB"
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _prob_to_heatmap_rgb(prob_map: np.ndarray) -> np.ndarray:
    prob_u8 = np.clip(prob_map * 255.0, 0.0, 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(prob_u8, cv2.COLORMAP_JET)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


try:
    detector = load_detector(CKPT_PATH)
except FileNotFoundError as exc:
    st.error(
        f"Model checkpoint missing: {exc}\n\n"
        f"Place `casia2_best_checkpoint.pth` at `{CKPT_PATH}` or set `VERIPIXEL_HF_REPO` "
        "and reload the app."
    )
    st.stop()
except Exception as exc:
    st.error(f"Failed to load checkpoint `{CKPT_PATH}`: {exc}")
    st.stop()

if detector.in_channels == 6:
    st.caption(
        f"Active model: **6-channel RGB + ELA** (`{detector.arch_name}` / "
        f"`{detector.encoder_name}` @ `{detector.img_size}×{detector.img_size}`)"
    )
else:
    st.caption(
        f"Active model: **3-channel RGB** (`{detector.arch_name}` / "
        f"`{detector.encoder_name}` @ `{detector.img_size}×{detector.img_size}`). "
        "ELA map is computed for visual forensic inspection."
    )

default_threshold = min(max(round(detector.best_threshold / 0.05) * 0.05, 0.10), 0.90)

with st.sidebar:
    st.header("Controls")
    threshold = st.slider(
        "Detection Threshold",
        min_value=0.10,
        max_value=0.90,
        value=float(default_threshold),
        step=0.05,
    )
    min_area_pct = st.slider(
        "Min Flagged Area (%) for Alert",
        min_value=0.5,
        max_value=10.0,
        value=1.5,
        step=0.5,
    )

    demo_files = sorted(DEMO_SAMPLES_DIR.glob("*.*")) if DEMO_SAMPLES_DIR.is_dir() else []
    selected_demo = st.selectbox(
        "Or Try a Built-in CASIA2 Sample",
        options=["(None — use uploaded image)"] + [p.name for p in demo_files],
    )

    with st.expander("Model Info"):
        st.write(f"**Architecture:** {detector.arch_name}")
        st.write(f"**Encoder:** {detector.encoder_name}")
        st.write(f"**Input Channels:** {detector.in_channels}")
        st.write(f"**Image Size:** {detector.img_size}×{detector.img_size}")
        st.write(f"**Device:** {detector.device.type}")

uploaded_file = st.file_uploader(
    "Upload an image to inspect",
    type=["jpg", "jpeg", "png", "tif", "tiff"],
)

gt_mask: np.ndarray | None = None
image_name: str | None = None
pil_img: Image.Image | None = None

if uploaded_file is not None:
    pil_img = Image.fromarray(load_rgb_image(uploaded_file))
    image_name = uploaded_file.name
elif selected_demo != "(None — use uploaded image)":
    demo_path = DEMO_SAMPLES_DIR / selected_demo
    if demo_path.is_file():
        pil_img = Image.fromarray(load_rgb_image(demo_path))
        image_name = demo_path.name
        gt_path = DEMO_MASKS_DIR / f"{demo_path.stem}_gt.png"
        if gt_path.is_file():
            gt_raw = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            if gt_raw is not None:
                gt_mask = (gt_raw > 127).astype(np.uint8) * 255

if pil_img is None or image_name is None:
    st.info("Upload a JPG, PNG, or TIFF image or pick a CASIA2 sample from the sidebar.")
    st.stop()

rgb_np = np.asarray(pil_img, dtype=np.uint8)
orig_h, orig_w = rgb_np.shape[:2]

result = detector.predict(rgb_np, threshold=threshold)
forged_pct = result["forged_pct"]

if forged_pct >= min_area_pct:
    st.error(
        f"Potential Manipulation Detected — {forged_pct:.2f}% of pixels flagged "
        f"(>= {min_area_pct:.1f}% alert threshold)."
    )
else:
    st.success(
        f"Likely Authentic / Low-Confidence Artifact — {forged_pct:.2f}% of pixels flagged "
        f"(< {min_area_pct:.1f}% alert threshold)."
    )

m1, m2, m3, m4 = st.columns(4)
m1.metric("Resolution", f"{orig_w} × {orig_h}")
m2.metric("Flagged Area (%)", f"{forged_pct:.2f}%")
m3.metric("Max Confidence", f"{result['max_prob']:.3f}")
m4.metric("Active Threshold", f"{threshold:.2f}")

heatmap_rgb = _prob_to_heatmap_rgb(result["prob_map"])
if gt_mask is not None:
    pred_bin = result["mask"].astype(np.float32)
    gt_bin = (gt_mask > 127).astype(np.float32)
    sample_iou, sample_f1 = mask_iou_f1(pred_bin, gt_bin)
    st.caption(
        f"Ground-truth comparison (`{image_name}`): **IoU = {sample_iou:.4f}**, "
        f"**Pixel F1 = {sample_f1:.4f}**"
    )
    cols = st.columns(5)
    cols[0].image(rgb_np, caption="Original Image", width="stretch")
    cols[1].image(gt_mask, caption="Ground Truth Mask", width="stretch")
    cols[2].image(result["ela"], caption="ELA Map", width="stretch")
    cols[3].image(heatmap_rgb, caption="Probability Heatmap", width="stretch")
    cols[4].image(result["overlay"], caption="Detected Overlay", width="stretch")
else:
    c1, c2, c3, c4 = st.columns(4)
    c1.image(rgb_np, caption="Original Image", width="stretch")
    c2.image(result["ela"], caption="ELA Map", width="stretch")
    c3.image(heatmap_rgb, caption="Probability Heatmap", width="stretch")
    c4.image(result["overlay"], caption="Detected Overlay", width="stretch")

stem = image_name.rsplit(".", 1)[0]
mask_png = _array_to_png_bytes((result["mask"] * 255).astype(np.uint8))
overlay_png = _array_to_png_bytes(result["overlay"])

d1, d2 = st.columns(2)
d1.download_button(
    "Download Overlay PNG",
    data=overlay_png,
    file_name=f"{stem}_overlay.png",
    mime="image/png",
)
d2.download_button(
    "Download Binary Mask PNG",
    data=mask_png,
    file_name=f"{stem}_mask.png",
    mime="image/png",
)
