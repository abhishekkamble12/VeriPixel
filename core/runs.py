"""Experiment run folders, index, run cards, and best-model promotion.

Shared by ```notebook.ipynb``` and ```scripts/train.py``` so every run lands in the
same layout under a VeriPixel output root:

```
VeriPixel/
  runs_index.csv
  runs/<YYYY-MM-DD_HHMM>_<model>[_smoke]/
    README.md, config.json, history.json
    checkpoints/best.pth, last.pth
    metrics/, plots/, splits/
  best_model/best.pth, model_card.md, metrics.json
```
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

INDEX_COLUMNS = [
    "run_name",
    "timestamp",
    "platform",
    "gpu",
    "model",
    "epochs_trained",
    "best_epoch",
    "threshold",
    "test_iou",
    "test_f1",
    "test_auc",
    "smoke_test",
    "git_commit",
    "run_path",
]

PLOT_FILES = (
    "sample_grid.png",
    "training_curves.png",
    "best_worst_predictions.png",
    "single_image_demo.png",
)

BEST_CKPT_CANDIDATES = (
    Path("checkpoints") / "best.pth",
    Path("best.pth"),
    Path("best_checkpoint.pth"),
    Path("casia2_best_checkpoint.pth"),
)
LAST_CKPT_CANDIDATES = (
    Path("checkpoints") / "last.pth",
    Path("last.pth"),
    Path("last_checkpoint.pth"),
)


@dataclass(frozen=True)
class RunPaths:
    """Resolved paths for one experiment run and its output root."""

    output_root: Path
    run_dir: Path
    run_name: str

    @property
    def checkpoints_dir(self) -> Path:
        return self.run_dir / "checkpoints"

    @property
    def metrics_dir(self) -> Path:
        return self.run_dir / "metrics"

    @property
    def plots_dir(self) -> Path:
        return self.run_dir / "plots"

    @property
    def splits_dir(self) -> Path:
        return self.run_dir / "splits"

    @property
    def best_ckpt(self) -> Path:
        found = find_best_checkpoint(self.run_dir)
        return found if found is not None else self.checkpoints_dir / "best.pth"

    @property
    def last_ckpt(self) -> Path:
        found = find_last_checkpoint(self.run_dir)
        return found if found is not None else self.checkpoints_dir / "last.pth"

    @property
    def history_path(self) -> Path:
        return self.run_dir / "history.json"

    @property
    def config_path(self) -> Path:
        return self.run_dir / "config.json"

    @property
    def readme_path(self) -> Path:
        return self.run_dir / "README.md"

    @property
    def index_path(self) -> Path:
        return self.output_root / "runs_index.csv"

    @property
    def best_model_dir(self) -> Path:
        return self.output_root / "best_model"


def default_output_root(env: str, cwd: str | Path | None = None) -> Path:
    """Return the VeriPixel output root for Colab, Kaggle, or a local machine."""
    if env == "colab":
        return Path("/content/drive/MyDrive/VeriPixel")
    if env == "kaggle":
        return Path("/kaggle/working/VeriPixel")
    return Path(cwd or Path.cwd()) / "outputs" / "VeriPixel"


def make_run_name(model: str, smoke_test: bool = False, when: datetime | None = None) -> str:
    """Build ```<YYYY-MM-DD_HHMM>_<model>[_smoke]```."""
    stamp = (when or datetime.now()).strftime("%Y-%m-%d_%H%M")
    tag = (model or "model").strip().replace(" ", "_")
    return f"{stamp}_{tag}_smoke" if smoke_test else f"{stamp}_{tag}"


def unique_run_dir(runs_root: Path, run_name: str) -> Path:
    """Return ```runs_root / run_name```, adding a numeric suffix if that folder exists."""
    candidate = runs_root / run_name
    if not candidate.exists():
        return candidate
    index = 2
    while True:
        candidate = runs_root / f"{run_name}_{index}"
        if not candidate.exists():
            return candidate
        index += 1


def model_tag_from_config(cfg: dict[str, Any]) -> str:
    """Return the short run-name tag (``baseline``, ``ela``, or ``cfg['model']``)."""
    if cfg.get("model"):
        return str(cfg["model"])
    if int(cfg.get("in_channels", 3)) == 6:
        return "ela"
    return "baseline"


def infer_output_root(run_dir: str | Path) -> Path:
    """If ```run_dir``` sits under ```.../runs/<name>```, the root is two levels up."""
    run_dir = Path(run_dir).resolve()
    if run_dir.parent.name == "runs":
        return run_dir.parent.parent
    return run_dir.parent


def resolve_run_dir(path: str | Path) -> Path:
    """Map a run folder or a checkpoint file (new or old layout) to the run folder."""
    path = Path(path)
    if path.is_dir():
        if path.name == "checkpoints":
            return path.parent
        return path
    if path.parent.name == "checkpoints":
        return path.parent.parent
    return path.parent


def find_checkpoint(run_or_file: str | Path, candidates: tuple[Path, ...]) -> Path | None:
    """Return the first existing checkpoint among ``candidates``."""
    path = Path(run_or_file)
    if path.is_file():
        return path
    search_roots = [path]
    if path.is_dir() and path.name == "checkpoints":
        search_roots.append(path.parent)
    for root in search_roots:
        for rel in candidates:
            cand = root / rel if root.is_dir() else root.parent / rel
            if cand.is_file():
                return cand
            # When ```path``` is a checkpoints/ directory, also try the bare filename.
            if path.is_dir() and path.name == "checkpoints":
                bare = path / rel.name
                if bare.is_file():
                    return bare
    return None


def find_best_checkpoint(run_or_file: str | Path) -> Path | None:
    """Locate ``best.pth`` / ``best_checkpoint.pth`` under a run folder or file."""
    return find_checkpoint(run_or_file, BEST_CKPT_CANDIDATES)


def find_last_checkpoint(run_or_file: str | Path) -> Path | None:
    """Locate ``last.pth`` / ``last_checkpoint.pth`` under a run folder or file."""
    return find_checkpoint(run_or_file, LAST_CKPT_CANDIDATES)


def uses_legacy_flat_layout(run_dir: str | Path) -> bool:
    """True when an existing run still stores checkpoints in the run root."""
    run_dir = Path(run_dir)
    has_legacy = (run_dir / "last_checkpoint.pth").is_file() or (run_dir / "best_checkpoint.pth").is_file()
    has_new = (run_dir / "checkpoints" / "last.pth").is_file() or (run_dir / "checkpoints" / "best.pth").is_file()
    return has_legacy and not has_new


def checkpoint_write_paths(run_dir: str | Path) -> tuple[Path, Path]:
    """Return (best, last) write paths. Existing old flat runs keep their original names."""
    run_dir = Path(run_dir)
    if uses_legacy_flat_layout(run_dir):
        return run_dir / "best_checkpoint.pth", run_dir / "last_checkpoint.pth"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir / "best.pth", ckpt_dir / "last.pth"


def ensure_run_layout(run_dir: str | Path, output_root: str | Path | None = None) -> RunPaths:
    """Create the tidy subfolders for a run and return its paths."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not uses_legacy_flat_layout(run_dir):
        for sub in ("checkpoints", "metrics", "plots", "splits"):
            (run_dir / sub).mkdir(parents=True, exist_ok=True)
    else:
        for sub in ("metrics", "plots", "splits"):
            (run_dir / sub).mkdir(parents=True, exist_ok=True)
    root = Path(output_root) if output_root is not None else infer_output_root(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    return RunPaths(output_root=root, run_dir=run_dir, run_name=run_dir.name)


def create_run(
    output_root: str | Path,
    model: str,
    smoke_test: bool = False,
    run_dir: str | Path | None = None,
    when: datetime | None = None,
) -> RunPaths:
    """Create a new run folder (or reuse ```run_dir```) under ```output_root```."""
    output_root = Path(output_root)
    runs_root = output_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    if run_dir is None:
        run_dir = unique_run_dir(runs_root, make_run_name(model, smoke_test, when))
    return ensure_run_layout(run_dir, output_root)


def git_commit(repo_root: str | Path | None = None) -> str:
    """Return ``git rev-parse HEAD``, or ``unknown`` when git is unavailable."""
    cwd = str(repo_root) if repo_root is not None else None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    return result.stdout.strip() or "unknown"


def detect_gpu_name() -> str:
    """Return the CUDA device name, or ``cpu`` when no GPU is visible."""
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return "cpu"


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def read_run_index(index_path: str | Path) -> list[dict[str, str]]:
    """Read ``runs_index.csv``, or return an empty list when the file is missing."""
    path = Path(index_path)
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_run_index(index_path: str | Path, row: dict[str, Any]) -> list[dict[str, str]]:
    """Append one index row. Replaces an existing row with the same ```run_name```."""
    path = Path(index_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = {col: _csv_value(row.get(col, "")) for col in INDEX_COLUMNS}
    rows = [r for r in read_run_index(path) if r.get("run_name") != normalized["run_name"]]
    rows.append(normalized)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    return rows


def _fmt_metric(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _best_epoch(history: dict[str, Any] | None) -> int | None:
    if not history:
        return None
    ious = history.get("val_iou") or []
    if not ious:
        return None
    return int(max(range(len(ious)), key=lambda i: float(ious[i]))) + 1


def write_run_card(run: RunPaths, payload: dict[str, Any]) -> Path:
    """Write an auto-generated ```README.md``` run card into the run folder."""
    config = payload.get("config") or {}
    summary = payload.get("test_metrics") or {}
    split_sizes = payload.get("split_sizes") or {}
    history = payload.get("history") or {}
    plots = []
    for name in PLOT_FILES:
        plot_path = run.plots_dir / name
        if plot_path.is_file():
            plots.append(name)

    per_type = summary.get("per_forgery_type") or {}
    type_rows = []
    for name, stats in per_type.items():
        type_rows.append(
            f"| {name} | {stats.get('count', '')} | {_fmt_metric(stats.get('iou'))} | "
            f"{_fmt_metric(stats.get('f1'))} | {_fmt_metric(stats.get('auc'))} |"
        )

    lines = [
        f"# Run `{run.run_name}`",
        "",
        f"- **Date:** {payload.get('timestamp', '')}",
        f"- **Environment:** {payload.get('platform', '')}",
        f"- **GPU:** {payload.get('gpu', '')}",
        f"- **Git commit:** `{payload.get('git_commit', '')}`",
        f"- **Model:** {payload.get('model', '')}",
        f"- **Smoke test:** {payload.get('smoke_test', False)}",
        f"- **Best epoch:** {payload.get('best_epoch', _best_epoch(history) or 'n/a')}",
        f"- **Epochs trained:** {payload.get('epochs_trained', len(history.get('train_loss') or []))}",
        f"- **Threshold:** {_fmt_metric(payload.get('threshold', summary.get('threshold')))}",
        "",
        "## Config",
        "",
        "```json",
        json.dumps(config, indent=2, default=str),
        "```",
        "",
        "## Data and splits",
        "",
        f"- Train: {split_sizes.get('train', 'n/a')}",
        f"- Val: {split_sizes.get('val', 'n/a')}",
        f"- Test: {split_sizes.get('test', 'n/a')}",
        f"- Metadata / matched records: {split_sizes.get('metadata', 'n/a')}",
        "",
        "## Test metrics",
        "",
        "| Metric | Value |",
        "| :--- | :---: |",
        f"| IoU | {_fmt_metric(summary.get('iou'))} |",
        f"| Pixel F1 | {_fmt_metric(summary.get('f1'))} |",
        f"| ROC-AUC | {_fmt_metric(summary.get('auc'))} |",
        f"| Tampered evaluated | {summary.get('tampered_evaluated', 'n/a')} |",
        f"| Authentic FPR | {_fmt_metric(summary.get('authentic_fpr'))} |",
        "",
    ]
    if type_rows:
        lines.extend(
            [
                "### Per forgery type",
                "",
                "| Type | Count | IoU | F1 | AUC |",
                "| :--- | :---: | :---: | :---: | :---: |",
                *type_rows,
                "",
            ]
        )
    if plots:
        lines.extend(["## Plots", ""])
        for name in plots:
            lines.append(f"![{name}](plots/{name})")
            lines.append("")
    run.readme_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return run.readme_path


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def current_best_iou(best_model_dir: str | Path) -> float | None:
    """Read the promoted model's test IoU, if ``metrics.json`` exists."""
    metrics_path = Path(best_model_dir) / "metrics.json"
    data = _read_json(metrics_path)
    value = data.get("test_iou", data.get("iou"))
    if value is None or value == "":
        return None
    return float(value)


def promote_best_model(
    run: RunPaths,
    test_iou: float | None,
    smoke_test: bool,
    metrics: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> bool:
    """Copy this run's best checkpoint into ```best_model/``` when it wins on test IoU.

    Smoke-test runs are never promoted. Returns True when ```best_model/``` was updated.
    """
    if smoke_test:
        return False
    if test_iou is None:
        return False
    previous = current_best_iou(run.best_model_dir)
    if previous is not None and float(test_iou) <= previous:
        return False

    source = find_best_checkpoint(run.run_dir)
    if source is None or not source.is_file():
        raise FileNotFoundError(f"No best checkpoint found in {run.run_dir}")

    run.best_model_dir.mkdir(parents=True, exist_ok=True)
    dest = run.best_model_dir / "best.pth"
    shutil.copy2(source, dest)

    payload = {
        "run_name": run.run_name,
        "run_path": str(run.run_dir),
        "source_checkpoint": str(source),
        "test_iou": float(test_iou),
        **(metrics or {}),
        **(extra or {}),
    }
    (run.best_model_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    card = [
        f"# Best model: `{run.run_name}`",
        "",
        f"- **Test IoU:** {_fmt_metric(test_iou)}",
        f"- **Test F1:** {_fmt_metric((metrics or {}).get('test_f1', (metrics or {}).get('f1')))}",
        f"- **Test AUC:** {_fmt_metric((metrics or {}).get('test_auc', (metrics or {}).get('auc')))}",
        f"- **Threshold:** {_fmt_metric((metrics or {}).get('threshold'))}",
        f"- **Source run:** `{run.run_dir}`",
        "- **Checkpoint:** `best_model/best.pth`",
        "",
        "This folder is updated only when a non-smoke run beats the previous test IoU.",
        "",
    ]
    (run.best_model_dir / "model_card.md").write_text("\n".join(card), encoding="utf-8")
    return True


def zip_run_folder(run_dir: str | Path, dest_dir: str | Path) -> Path:
    """Zip a run folder into ```dest_dir/<run_name>.zip```."""
    run_dir = Path(run_dir)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / f"{run_dir.name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(run_dir.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=str(Path(run_dir.name) / path.relative_to(run_dir)))
    return zip_path


def split_sizes_from_dir(splits_dir: str | Path) -> dict[str, int]:
    """Count data rows in ``train/val/test/metadata.csv`` when those files exist."""
    splits_dir = Path(splits_dir)
    sizes: dict[str, int] = {}
    for name in ("train", "val", "test", "metadata"):
        csv_path = splits_dir / f"{name}.csv"
        if csv_path.is_file():
            with csv_path.open("r", encoding="utf-8") as f:
                sizes[name] = max(sum(1 for _ in f) - 1, 0)
    return sizes


def finalize_run(
    run: RunPaths,
    *,
    platform: str,
    model: str,
    smoke_test: bool,
    config: dict[str, Any] | None = None,
    history: dict[str, Any] | None = None,
    test_metrics: dict[str, Any] | None = None,
    threshold: float | None = None,
    gpu: str | None = None,
    git_sha: str | None = None,
    timestamp: str | None = None,
    repo_root: str | Path | None = None,
    zip_kaggle: bool = False,
) -> dict[str, Any]:
    """Write the run card, append the index, maybe promote, and optionally zip on Kaggle."""
    history = history or _read_json(run.history_path)
    config = config or _read_json(run.config_path)
    test_metrics = test_metrics or _read_json(run.metrics_dir / "test_metrics.json")
    stamp = timestamp or datetime.now().isoformat(timespec="seconds")
    gpu_name = gpu if gpu is not None else detect_gpu_name()
    commit = git_sha if git_sha is not None else git_commit(repo_root)
    best_epoch = _best_epoch(history)
    epochs_trained = len(history.get("train_loss") or [])
    thr = threshold if threshold is not None else test_metrics.get("threshold")

    card_payload = {
        "timestamp": stamp,
        "platform": platform,
        "gpu": gpu_name,
        "git_commit": commit,
        "model": model,
        "smoke_test": smoke_test,
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
        "threshold": thr,
        "config": config.get("config", config),
        "history": history,
        "test_metrics": test_metrics,
        "split_sizes": split_sizes_from_dir(run.splits_dir),
    }
    card_path = write_run_card(run, card_payload)

    index_row = {
        "run_name": run.run_name,
        "timestamp": stamp,
        "platform": platform,
        "gpu": gpu_name,
        "model": model,
        "epochs_trained": epochs_trained,
        "best_epoch": best_epoch if best_epoch is not None else "",
        "threshold": "" if thr is None else thr,
        "test_iou": test_metrics.get("iou", ""),
        "test_f1": test_metrics.get("f1", ""),
        "test_auc": test_metrics.get("auc", ""),
        "smoke_test": smoke_test,
        "git_commit": commit,
        "run_path": str(run.run_dir),
    }
    index_rows = append_run_index(run.index_path, index_row)

    promoted = promote_best_model(
        run,
        None if test_metrics.get("iou") in (None, "") else float(test_metrics["iou"]),
        smoke_test=smoke_test,
        metrics={
            "test_iou": test_metrics.get("iou"),
            "test_f1": test_metrics.get("f1"),
            "test_auc": test_metrics.get("auc"),
            "threshold": thr,
            "model": model,
            "git_commit": commit,
        },
    )

    zip_path = None
    if zip_kaggle:
        zip_path = zip_run_folder(run.run_dir, Path("/kaggle/working"))

    return {
        "run_card": str(card_path),
        "index_path": str(run.index_path),
        "index_rows": index_rows,
        "promoted": promoted,
        "zip_path": None if zip_path is None else str(zip_path),
        "best_checkpoint": str(find_best_checkpoint(run.run_dir) or run.best_ckpt),
    }
