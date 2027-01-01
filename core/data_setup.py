"""Dataset download, mask extraction, and clone helpers used by the notebook."""

from __future__ import annotations

import base64
import http.client
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
import zipfile
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urljoin

from core.splits import find_casia_dirs, find_kaggle_casia_root

MASK_REPO_URL = "https://github.com/namtpham/casia2groundtruth.git"
MASK_ZIP_NAME = "CASIA2.0_Groundtruth.zip"

CASIA_DATASET = "sophatvathana/casia-dataset"
CASIA_DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{CASIA_DATASET}"
CASIA_DATASET_PAGE = f"https://www.kaggle.com/datasets/{CASIA_DATASET}"
KAGGLE_TOKEN_SETTINGS = "https://www.kaggle.com/settings/api"
DOWNLOAD_MARKER = ".veripixel_download_complete"
USER_AGENT = "VeriPixel-notebook/1.0"
_SECRET_ENV_NAMES = ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY")
_REDIRECT_CODES = {301, 302, 303, 307, 308}


class DatasetDownloadError(RuntimeError):
    """Raised when the CASIA archive cannot be downloaded or extracted."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Capture Kaggle's signed download URL without following it automatically."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        return None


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
    expected = _mask_count_in_zip(zip_path)
    have = sum(1 for _ in extracted.rglob("*_gt.png")) if extracted.is_dir() else 0
    if have < expected:
        tmp = extracted.parent / f"{extracted.name}.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        safe_extract_zip(zip_path, tmp)
        if extracted.exists():
            shutil.rmtree(extracted)
        tmp.rename(extracted)
    mask_dirs = find_casia_dirs(extracted)
    mask_root = mask_dirs["mask_dir"] or extracted
    return repo, Path(mask_root)


def _mask_count_in_zip(zip_path: Path) -> int:
    """Count ``*_gt.png`` members so a partial extract is not treated as complete."""
    with zipfile.ZipFile(zip_path) as zf:
        return sum(1 for name in zf.namelist() if name.lower().endswith("_gt.png"))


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
    if casia_download_ready(target):
        return target
    return None


def casia_download_ready(target: str | Path) -> bool:
    """True when a previous download finished extracting CASIA2 tampered images.

    A leftover ``.partial`` archive or an interrupted extract is treated as
    incomplete so a retry does not skip the download.
    """
    target = Path(target)
    zip_path = _zip_path_for(target)
    partial_path = _partial_path_for(target)
    tmp_extract = target.parent / f"{target.name}.tmp"
    if partial_path.exists() or tmp_extract.exists():
        return False
    if not target.is_dir() or find_casia_dirs(target)["tp_dir"] is None:
        return False
    if (target / DOWNLOAD_MARKER).is_file():
        return True
    # Older notebook runs unzipped with the Kaggle CLI and left no marker.
    # Reuse those trees unless a leftover zip shows extraction never finished.
    return not zip_path.exists()


def load_kaggle_credentials(
    extra: Mapping[str, str] | None = None,
    *,
    kaggle_dir: str | Path | None = None,
) -> dict[str, str]:
    """Collect optional Kaggle credentials without printing or writing them.

    Preference order: ``KAGGLE_API_TOKEN``, then legacy username/key. Values may
    come from ``extra`` (for example Colab Secrets), environment variables, or
    existing files under ``~/.kaggle``. Missing credentials are normal: the
    public CASIA dataset can be downloaded without an account.
    """
    values: dict[str, str] = {}
    extra = extra or {}
    for name in _SECRET_ENV_NAMES:
        candidate = _clean_secret(extra.get(name)) or _clean_secret(os.environ.get(name))
        if candidate:
            values[name] = candidate

    config_dir = Path(kaggle_dir) if kaggle_dir is not None else Path.home() / ".kaggle"
    if "KAGGLE_API_TOKEN" not in values:
        token_file = config_dir / "access_token"
        if token_file.is_file():
            token = _read_secret_file(token_file)
            if token:
                values["KAGGLE_API_TOKEN"] = token
    if "KAGGLE_USERNAME" not in values or "KAGGLE_KEY" not in values:
        legacy = config_dir / "kaggle.json"
        if legacy.is_file():
            try:
                payload = json.loads(legacy.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                payload = {}
            if isinstance(payload, dict):
                user = _clean_secret(payload.get("username"))
                key = _clean_secret(payload.get("key"))
                if user and "KAGGLE_USERNAME" not in values:
                    values["KAGGLE_USERNAME"] = user
                if key and "KAGGLE_KEY" not in values:
                    values["KAGGLE_KEY"] = key
    return values


def kaggle_auth_headers(credentials: Mapping[str, str] | None) -> dict[str, str]:
    """Return an Authorization header for a token or legacy username/key pair."""
    credentials = credentials or {}
    token = _clean_secret(credentials.get("KAGGLE_API_TOKEN"))
    if token:
        return {"Authorization": f"Bearer {token}"}
    user = _clean_secret(credentials.get("KAGGLE_USERNAME"))
    key = _clean_secret(credentials.get("KAGGLE_KEY"))
    if user and key:
        encoded = base64.b64encode(f"{user}:{key}".encode()).decode("ascii")
        return {"Authorization": f"Basic {encoded}"}
    return {}


def download_error_message(detail: str | None = None) -> str:
    """Beginner-friendly instructions that never include credential values."""
    lines = [
        "Could not download the public CASIA dataset from Kaggle.",
        "This dataset is normally available without an account. Check that this "
        "runtime has internet access, then rerun the dataset setup cell.",
        "",
        "If Kaggle asks you to sign in or accept the dataset terms:",
        "  1. Create a free account at https://www.kaggle.com",
        f"  2. Open {KAGGLE_TOKEN_SETTINGS} and click Generate New Token",
        "  3. On Colab, open the key icon (Secrets), add a secret named "
        "KAGGLE_API_TOKEN, paste the token, turn on notebook access, and rerun",
        "  4. Older Kaggle username/key pairs still work as Colab Secrets "
        "KAGGLE_USERNAME and KAGGLE_KEY",
        "",
        f"Dataset page: {CASIA_DATASET_PAGE}",
        "You can also skip the download by setting DATA_ROOT (or "
        "VERIPIXEL_DATA_ROOT) to a folder that already contains CASIA2/Tp.",
    ]
    if detail:
        lines.insert(1, f"Details: {detail}")
    return "\n".join(lines)


def ensure_casia_images(
    env: str,
    data_root: str | Path | None,
    data_dir: str | Path,
    kaggle_input: str | Path = "/kaggle/input",
    *,
    credentials: Mapping[str, str] | None = None,
    download_url: str = CASIA_DOWNLOAD_URL,
) -> Path:
    """Locate CASIA images or download the public Kaggle archive when needed."""
    local = resolve_kaggle_or_local_images(env, data_root, data_dir, kaggle_input)
    if local is not None:
        print("Using image root:", local)
        return local

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / "casia-dataset"
    zip_path = _zip_path_for(target)

    if zip_path.is_file() and zipfile.is_zipfile(zip_path):
        print("Reusing previously downloaded archive:", zip_path)
    else:
        creds = dict(credentials) if credentials is not None else load_kaggle_credentials()
        _download_casia_archive(zip_path, download_url, creds)

    _extract_casia_archive(zip_path, target)
    if find_casia_dirs(target)["tp_dir"] is None:
        raise DatasetDownloadError(
            download_error_message(
                f"Downloaded CASIA data but could not find CASIA2/Tp under {target}"
            )
        )
    print("CASIA images ready:", target)
    return target


def safe_extract_zip(zip_path: str | Path, dest: str | Path) -> None:
    """Extract ``zip_path`` into ``dest``, rejecting absolute paths and ``..``."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    dest_root = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            member = Path(info.filename)
            if member.is_absolute() or ".." in member.parts:
                raise DatasetDownloadError(
                    f"Refusing to extract unsafe path {info.filename!r} from {zip_path}"
                )
            target = (dest / info.filename).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise DatasetDownloadError(
                    f"Refusing to extract unsafe path {info.filename!r} from {zip_path}"
                )
        zf.extractall(dest)


def _clean_secret(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _read_secret_file(path: Path) -> str | None:
    """Read a credential file, ignoring unreadable or non-text leftovers."""
    try:
        return _clean_secret(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return None


def _zip_path_for(target: Path) -> Path:
    return target.parent / f"{target.name}.zip"


def _partial_path_for(target: Path) -> Path:
    return target.parent / f"{target.name}.zip.partial"


def _download_casia_archive(
    zip_path: Path,
    download_url: str,
    credentials: Mapping[str, str],
) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = zip_path.with_name(zip_path.name + ".partial")
    headers = kaggle_auth_headers(credentials)
    used_auth = bool(headers)
    if used_auth:
        print("Trying the CASIA download with the Kaggle credentials found in this runtime.")
    else:
        print("Downloading the public CASIA dataset from Kaggle (no account needed).")

    try:
        _download_with_resume(download_url, partial_path, headers)
    except DatasetDownloadError as first_error:
        if not used_auth:
            raise DatasetDownloadError(download_error_message(str(first_error))) from first_error
        print(
            "Authenticated download did not succeed. Retrying the public download "
            "without credentials."
        )
        try:
            _download_with_resume(download_url, partial_path, {})
        except DatasetDownloadError as second_error:
            raise DatasetDownloadError(
                download_error_message(str(second_error))
            ) from second_error

    if not zipfile.is_zipfile(partial_path):
        partial_path.unlink(missing_ok=True)
        raise DatasetDownloadError(
            download_error_message("The downloaded file is not a valid zip archive.")
        )
    partial_path.replace(zip_path)


def _download_with_resume(url: str, partial_path: Path, headers: Mapping[str, str]) -> None:
    existing = partial_path.stat().st_size if partial_path.is_file() else 0
    request_headers = {"User-Agent": USER_AGENT, **headers}
    if existing:
        request_headers["Range"] = f"bytes={existing}-"
        print(f"Resuming interrupted download at {existing} bytes.")

    try:
        response, final_url = _open_download(url, request_headers)
    except DatasetDownloadError as exc:
        if existing and "HTTP 416" in str(exc):
            if zipfile.is_zipfile(partial_path):
                print("Partial archive is already complete.")
                return
            partial_path.unlink(missing_ok=True)
            _download_with_resume(url, partial_path, headers)
            return
        raise
    except Exception as exc:  # network failures, timeouts
        raise DatasetDownloadError(str(exc)) from exc

    try:
        status = getattr(response, "status", None) or response.getcode()
        if existing and status == 200:
            # Server ignored Range; start over.
            existing = 0
            partial_path.unlink(missing_ok=True)
        mode = "ab" if existing and status == 206 else "wb"
        if mode == "wb":
            existing = 0
        total = _content_total(response, existing)
        downloaded = existing
        last_report = downloaded
        with partial_path.open(mode) as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if downloaded - last_report >= 50 * 1024 * 1024 or (
                    total is not None and downloaded >= total
                ):
                    _report_progress(downloaded, total)
                    last_report = downloaded
        if downloaded == existing and existing == 0:
            raise DatasetDownloadError("The download returned no data.")
        if total is not None and downloaded < total:
            raise DatasetDownloadError(
                f"Download stopped early ({downloaded} of {total} bytes)."
            )
        _report_progress(downloaded, total)
    except (OSError, http.client.IncompleteRead) as exc:
        raise DatasetDownloadError(f"The download was interrupted: {exc}") from exc
    finally:
        response.close()
    del final_url


def _open_download(url: str, headers: Mapping[str, str]):
    """Open ``url``, following a Kaggle redirect without forwarding credentials."""
    request = urllib.request.Request(url, headers=dict(headers))
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        response = opener.open(request, timeout=60)
        return response, url
    except urllib.error.HTTPError as exc:
        if exc.code not in _REDIRECT_CODES:
            raise DatasetDownloadError(_http_error_detail(exc)) from exc
        location = exc.headers.get("Location")
        exc.close()
        if not location:
            raise DatasetDownloadError(
                "Kaggle redirected the download without a Location header."
            ) from None
        next_url = urljoin(url, location)
        # Signed storage URLs must not receive the Kaggle Authorization header.
        follow = urllib.request.Request(next_url, headers={"User-Agent": USER_AGENT})
        range_header = headers.get("Range")
        if range_header:
            follow.add_header("Range", range_header)
        try:
            return urllib.request.urlopen(follow, timeout=120), next_url
        except urllib.error.HTTPError as follow_exc:
            raise DatasetDownloadError(_http_error_detail(follow_exc)) from follow_exc


def _content_total(response, already: int) -> int | None:  # noqa: ANN001
    content_range = response.headers.get("Content-Range")
    if content_range and "/" in content_range:
        total_text = content_range.rsplit("/", 1)[-1]
        if total_text.isdigit():
            return int(total_text)
    length = response.headers.get("Content-Length")
    if length and length.isdigit():
        return already + int(length)
    return None


def _report_progress(downloaded: int, total: int | None) -> None:
    if total:
        pct = 100.0 * downloaded / total
        print(f"  downloaded {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%)")
    else:
        print(f"  downloaded {downloaded / 1e6:.1f} MB")


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    # Do not include response bodies; they can echo request headers.
    return f"HTTP {exc.code} from {exc.geturl().split('?', 1)[0]}"


def _extract_casia_archive(zip_path: Path, target: Path) -> None:
    tmp = target.parent / f"{target.name}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    print("Extracting", zip_path.name, "...")
    try:
        safe_extract_zip(zip_path, tmp)
    except zipfile.BadZipFile as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        zip_path.unlink(missing_ok=True)
        raise DatasetDownloadError(
            download_error_message("The downloaded archive is incomplete or corrupt.")
        ) from exc
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    (tmp / DOWNLOAD_MARKER).write_text("ok\n", encoding="utf-8")
    if target.exists():
        shutil.rmtree(target)
    tmp.rename(target)
    zip_path.unlink(missing_ok=True)
