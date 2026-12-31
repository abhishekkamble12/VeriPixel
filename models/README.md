# VeriPixel Model Checkpoints

See [`MODEL_CARD.md`](MODEL_CARD.md) for intended use, data, metrics, limitations, and ethics.

Place your trained PyTorch checkpoint at:

```text
models/casia2_best_checkpoint.pth
```

`TamperDetector` also accepts the tidy run layout:

```text
outputs/VeriPixel/runs/<run>/checkpoints/best.pth
outputs/VeriPixel/best_model/best.pth
outputs/VeriPixel/best_model/          # directory containing best.pth
```

A run folder, a `best_model/` folder, or the older `best_checkpoint.pth` name all load. The Streamlit app looks at `models/casia2_best_checkpoint.pth` first, then `outputs/VeriPixel/best_model/`.

Or configure `VERIPIXEL_HF_REPO=<username>/<repo>` in your environment (for example on Hugging Face Spaces) so `TamperDetector` downloads `casia2_best_checkpoint.pth` automatically via `huggingface_hub`.

## Security & Schema

Checkpoints are loaded strictly with `torch.load(..., weights_only=True)` in `core/inference.py` (no arbitrary pickle execution).

Supported `weights_only=True`-safe formats:

1. **Structured metadata dict** (produced by `scripts/train.py`):
   - `model_state_dict`: pure tensor `state_dict`
   - `arch`: `"Unet"` or `"UnetPlusPlus"`
   - `encoder_name`: e.g. `"efficientnet-b3"` or `"resnet34"`
   - `in_channels`: `6` (RGB + ELA) or `3` (RGB)
   - `img_size`: `384` or `256`
   - `ela_quality`: `90`
   - `best_threshold`: tuned float threshold
   - `mean` / `std`: Python float lists
2. **Raw `state_dict` (`OrderedDict`)** for the CASIA2 `Unet` (`resnet34`, `in_channels=3`, `img_size=256`) baseline.
