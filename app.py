import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from core.inference import TamperDetector

CKPT_PATH = "models/casia2_best_checkpoint.pth"

st.set_page_config(
    page_title="Image Forgery Localization (RGB + ELA)",
    layout="wide",
)

st.title("Image Forgery Localization (RGB + ELA)")


@st.cache_resource
def load_detector(ckpt_path: str) -> TamperDetector:
    return TamperDetector(ckpt_path)


def _array_to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    if arr.ndim == 2:
        Image.fromarray(arr, mode="L").save(buf, format="PNG")
    else:
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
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
        f"Place `casia2_best_checkpoint.pth` at `{CKPT_PATH}` and reload the app."
    )
    st.stop()
except Exception as exc:
    st.error(f"Failed to load checkpoint `{CKPT_PATH}`: {exc}")
    st.stop()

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

if uploaded_file is None:
    st.info("Upload a JPG, PNG, or TIFF image to run forgery localization.")
    st.stop()

pil_img = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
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
c1, c2, c3, c4 = st.columns(4)
c1.image(rgb_np, caption="Original Image", use_container_width=True)
c2.image(result["ela"], caption="ELA Map", use_container_width=True)
c3.image(heatmap_rgb, caption="Probability Heatmap", use_container_width=True)
c4.image(result["overlay"], caption="Detected Overlay", use_container_width=True)

stem = uploaded_file.name.rsplit(".", 1)[0]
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
