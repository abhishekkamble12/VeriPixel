# Model Checkpoints

Place your trained PyTorch checkpoint at:

```text
models/casia2_best_checkpoint.pth
```

## Supported Checkpoint Formats

`core/inference.py` automatically detects and loads either format:

1. **6-channel RGB + ELA metadata dict** (`UnetPlusPlus`, `efficientnet-b3`):
   - `model_state_dict`
   - `encoder_name` (default `"efficientnet-b3"`)
   - `in_channels` (default `6`)
   - `img_size` (default `384`)
   - `ela_quality` (default `90`)
   - `best_threshold` (default `0.5`)
   - `mean` (`[0.485, 0.456, 0.406]`)
   - `std` (`[0.229, 0.224, 0.225]`)
2. **Raw `state_dict` (`OrderedDict`)** (e.g. 3-channel `Unet` with `resnet34` encoder), falling back to RGB normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), `img_size=384`, `ela_quality=90`, and `best_threshold=0.5`.
