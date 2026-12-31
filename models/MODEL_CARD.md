# VeriPixel model card

## Model details

- **Name:** VeriPixel forgery localization
- **Task:** Pixel-level image manipulation localization (binary mask)
- **Architectures:**
  - Baseline: `Unet` + `resnet34`, 3-channel RGB, `256×256`
  - Upgraded pipeline: `UnetPlusPlus` + `efficientnet-b3`, 6-channel RGB+ELA, `384×384`
- **Framework:** PyTorch, `segmentation-models-pytorch`
- **License:** MIT (this repository). Training data is **not** redistributed here.
- **Checkpoint format:** `torch.load(..., weights_only=True)` structured dict, or a raw `state_dict` for the 3-channel baseline.

## Intended use

Portfolio, research, and educational demonstration of:

- leakage-aware CASIA 2.0 splitting
- tamper localization metrics (IoU, pixel F1, ROC-AUC)
- a Streamlit inspection UI with ELA visualization

This software is **not** a forensic product, legal evidence tool, or content-moderation system. Predictions can be wrong, especially on recompressed, resized, or out-of-distribution images.

## Training data

- **CASIA 2.0** images: Dong, Wang, and Tan, *CASIA Image Tampering Detection Evaluation Database*, IEEE ChinaSIP 2013. Commonly mirrored as [Kaggle sophatvathana/casia-dataset](https://www.kaggle.com/datasets/sophatvathana/casia-dataset).
- **Ground-truth masks:** [namtpham/casia2groundtruth](https://github.com/namtpham/casia2groundtruth). Pham, Lee, Kwon, and Park, *Hybrid Image-Retrieval Method for Image-Splicing Validation*, Symmetry 2019.

The repository includes four real CASIA 2.0 demo pairs under `demo_images/` for UI verification. Full CASIA 2.0 images and masks are downloaded by the notebook from the original hosts and are **not** stored in git.

Splits keep every image that shares a source photograph in a single split (union-find over CASIA filename tokens). Authentic (`Au`) images can be included as all-zero masks.

## Metrics

Only numbers already recorded in this repository are listed. No new full-dataset scores are claimed in this card.

| Source | Split / sample | IoU | Pixel F1 | Pixel ROC-AUC |
| :--- | :--- | :---: | :---: | :---: |
| Old 3-channel RGB pipeline (README / assets) | 731 CASIA 2.0 test images | 0.2704 | 0.3218 | — |
| `scripts/evaluate_folder.py` on `demo_images/` | 4 real CASIA 2.0 pairs | 0.3528 | 0.4129 | 0.8899 |

The current grouped-split pipeline (authentic images, native-resolution test metrics, validation-tuned threshold) has **not** been re-run on the full CASIA 2.0 test set. Those results are pending a full Colab or Kaggle GPU run.

Validation IoU during training is the mean over **tampered** images only. Authentic images are scored separately as false-positive rate (flagged area ≥ 1.5%).

## Limitations

- The published baseline checkpoint was trained on tampered pairs only, so smooth authentic regions can trigger false positives.
- ELA is weak on PNG, heavily recompressed social-media images, and splices saved at matching JPEG quality.
- Resizing to `256×256` or `384×384` discards high-frequency traces and small edited regions.
- CASIA 2.0 is an older academic dataset. Performance will not transfer unchanged to modern phone photos.
- Copy-move edits from the same photograph are a known failure mode of the RGB baseline.

## Ethical considerations

- Forgery localization can help people inspect suspicious images, and it can also be misused to probe or evade detectors.
- False accusations are harmful. A flagged overlay is a model hypothesis, not proof of manipulation.
- Do not use this model for legal, journalistic, employment, or moderation decisions without independent forensic review.
- CASIA images depict people and scenes collected for research. Follow the dataset hosts' terms; do not scrape or republish the full dataset from this project.

## How to load

Place weights at `models/casia2_best_checkpoint.pth`, pass a run folder / `best_model/best.pth`, or set `VERIPIXEL_HF_REPO`. See [`models/README.md`](README.md).
