"""Dataset download, mask extraction, and clone helpers used by the notebook."""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

from core.splits import find_casia_dirs, find_kaggle_casia_root

MASK_REPO_URL = "https://github.com/namtpham/casia2groundtruth.git"
MASK_ZIP_NAME = "CASIA2.0_Groundtruth.zip"


def clone_or_update_repo(
    target: str | Path,
    url: str,
    branch: str | None = None,
    *,
    pull: bool = True,
) -> Path:
    """Clone ``url`` into ``target``, or update an existing checkout.

    Safe to call twice: an existing git checkout is pulled (when ``pull``),
    a non-empty folder that already contains the project is reused, and a
    fresh clone is only started when ``target`` is missing or empty.
    """
    target = Path(target)
    if (target / ".git").is_dir():
        if pull:
            subprocess.run(
                ["git", "-C", str(target), "pull", "--ff-only"],
                check=False,
            )
        return target
    if target.exists() and any(target.iterdir()):
        if (target / "core" / "training.py").is_file() or (target / MASK_ZIP_NAME).is_file():
            return target
        raise FileExistsError(
            f"Cannot clone into non-empty directory {target}. "
            "Remove it or point the notebook at an existing checkout."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone"]
    if branch:
        cmd.extend(["--branch", branch])
    cmd.extend([url, str(target)])
    subprocess.check_call(cmd)
    return target


def ensure_ground_truth_masks(
    data_dir: str | Path,
    data_root: str | Path | None = None,
) -> tuple[Path, Path]:
    """Return ``(mask_repo, mask_root)``.

    ``mask_repo`` holds ``Notes/fileNamesCorrection.xlsx``. ``mask_root`` is the
    folder that actually contains extracted ``*_gt.png`` files. These used to be
    the same path, so Colab/Kaggle runs searched the git clone and missed masks
    that had been unzipped into a sibling directory.
    """
    if data_root:
        root = Path(data_root)
        return root, root

    data_dir = Path(data_dir)
    repo = data_dir / "casia2groundtruth"
    zip_path = repo / MASK_ZIP_NAME
    if not zip_path.is_file():
        if repo.exists():
            clone_or_update_repo(repo, MASK_REPO_URL, pull=True)
        else:
            subprocess.check_call(
                ["git", "clone", "--depth", "1", MASK_REPO_URL, str(repo)]
            )
        if not zip_path.is_file():
            raise FileNotFoundError(f"{MASK_ZIP_NAME} not found in {repo}")

    extracted = data_dir / "casia2groundtruth_extracted"
    extracted.mkdir(parents=True, exist_ok=True)
    if not any(extracted.rglob("*_gt.png")):
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extracted)
    mask_dirs = find_casia_dirs(extracted)
    mask_root = mask_dirs["mask_dir"] or extracted
    return repo, Path(mask_root)


def resolve_kaggle_or_local_images(
    env: str,
    data_root: str | Path | None,
    data_dir: str | Path,
    kaggle_input: str | Path = "/kaggle/input",
) -> Path | None:
    """Return a local/Kaggle image root, or ``None`` when a Colab download is needed."""
    if data_root:
        return Path(data_root)
    if env == "kaggle":
        return find_kaggle_casia_root(kaggle_input)
    target = Path(data_dir) / "casia-dataset"
    if target.is_dir() and find_casia_dirs(target)["tp_dir"] is not None:
        return target
    return None
