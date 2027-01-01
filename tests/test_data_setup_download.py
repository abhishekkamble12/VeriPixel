"""CASIA download, credential handling, and interrupted-extract recovery."""

from __future__ import annotations

import io
import json
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.data_setup import (  # noqa: E402
    DOWNLOAD_MARKER,
    DatasetDownloadError,
    casia_download_ready,
    download_error_message,
    ensure_casia_images,
    kaggle_auth_headers,
    load_kaggle_credentials,
    resolve_kaggle_or_local_images,
    safe_extract_zip,
)
from core.splits import find_casia_dirs  # noqa: E402
from scripts.make_synthetic_data import make_synthetic_casia  # noqa: E402


def _casia_zip_bytes(*, include_casia1: bool = True, slip: bool = False) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        if include_casia1:
            zf.writestr("CASIA1/Au/Au_ani_00001.jpg", b"casia1-au")
            zf.writestr("CASIA1/Sp/Sp_D_00001.jpg", b"casia1-sp")
        zf.writestr("casia/CASIA2/Tp/Tp_D_CRN_M_N_pla00001_nat00001_10001.jpg", b"tp")
        zf.writestr("casia/CASIA2/Au/Au_ani_00001.jpg", b"au")
        if slip:
            zf.writestr("../escape.txt", b"nope")
    return buffer.getvalue()


class _DownloadServer:
    def __init__(
        self,
        payload: bytes,
        *,
        redirect: bool = False,
        require_auth: bool = False,
        fail_auth: bool = False,
        truncate_first: int = 0,
    ) -> None:
        self.payload = payload
        self.redirect = redirect
        self.require_auth = require_auth
        self.fail_auth = fail_auth
        self.truncate_first = truncate_first
        self.requests: list[dict[str, str]] = []
        self._hits = 0
        handler = self._make_handler()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address
        return f"http://{host}:{port}/download"

    def _make_handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A003
                return

            def do_GET(self):  # noqa: N802
                auth = self.headers.get("Authorization", "")
                server.requests.append(
                    {
                        "path": self.path,
                        "authorization": auth,
                        "range": self.headers.get("Range", ""),
                    }
                )
                if server.redirect and self.path.startswith("/download"):
                    self.send_response(302)
                    self.send_header("Location", "/archive.zip")
                    self.end_headers()
                    return
                if server.fail_auth and auth:
                    self.send_response(401)
                    self.end_headers()
                    return
                if server.require_auth and not auth:
                    self.send_response(403)
                    self.end_headers()
                    return
                payload = server.payload
                start = 0
                range_header = self.headers.get("Range", "")
                if range_header.startswith("bytes="):
                    start = int(range_header.split("=", 1)[1].split("-", 1)[0] or 0)
                    if start >= len(payload):
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(payload)}")
                        self.end_headers()
                        return
                    self.send_response(206)
                    self.send_header(
                        "Content-Range",
                        f"bytes {start}-{len(payload) - 1}/{len(payload)}",
                    )
                    body = payload[start:]
                else:
                    self.send_response(200)
                    body = payload
                server._hits += 1
                if server.truncate_first and server._hits == 1:
                    body = body[: server.truncate_first]
                    self.send_header("Content-Length", str(len(payload) - start))
                    self.end_headers()
                    self.wfile.write(body)
                    self.close_connection = True
                    return
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return Handler

    def __enter__(self) -> _DownloadServer:
        self.thread.start()
        return self

    def __exit__(self, *args) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def test_unauthenticated_download_extracts_casia2(tmp_path: Path) -> None:
    payload = _casia_zip_bytes()
    with _DownloadServer(payload, redirect=True) as server:
        root = ensure_casia_images(
            "colab",
            None,
            tmp_path,
            download_url=server.url,
            credentials={},
        )
    found = find_casia_dirs(root)
    assert found["tp_dir"] is not None and "CASIA2" in str(found["tp_dir"])
    assert found["au_dir"] is not None and "CASIA2" in str(found["au_dir"])
    assert (root / DOWNLOAD_MARKER).is_file()
    assert not (tmp_path / "casia-dataset.zip.partial").exists()
    assert server.requests[0]["authorization"] == ""


def test_token_and_legacy_credentials_are_sent(tmp_path: Path) -> None:
    payload = _casia_zip_bytes(include_casia1=False)
    token = "unit-test-token-value"
    with _DownloadServer(payload, require_auth=True) as server:
        ensure_casia_images(
            "local",
            None,
            tmp_path / "token",
            download_url=server.url,
            credentials={"KAGGLE_API_TOKEN": token},
        )
        assert server.requests[0]["authorization"] == f"Bearer {token}"

    user, key = "legacy-user", "legacy-key-value"
    with _DownloadServer(payload, require_auth=True) as server:
        ensure_casia_images(
            "local",
            None,
            tmp_path / "legacy",
            download_url=server.url,
            credentials={"KAGGLE_USERNAME": user, "KAGGLE_KEY": key},
        )
        header = server.requests[0]["authorization"]
        assert header.startswith("Basic ")
        assert user not in header
        assert key not in header


def test_failed_auth_falls_back_to_public_download(tmp_path: Path) -> None:
    payload = _casia_zip_bytes()
    secret = "should-never-appear-in-errors"
    with _DownloadServer(payload, fail_auth=True) as server:
        root = ensure_casia_images(
            "colab",
            None,
            tmp_path,
            download_url=server.url,
            credentials={"KAGGLE_API_TOKEN": secret},
        )
    assert find_casia_dirs(root)["tp_dir"] is not None
    assert any(req["authorization"].startswith("Bearer ") for req in server.requests)
    assert any(req["authorization"] == "" for req in server.requests)


def test_download_failure_message_is_beginner_friendly_and_hides_secrets(
    tmp_path: Path,
) -> None:
    secret = "super-secret-kaggle-token"
    with _DownloadServer(b"not-a-zip", require_auth=True) as server:
        with pytest.raises(DatasetDownloadError) as excinfo:
            ensure_casia_images(
                "colab",
                None,
                tmp_path,
                download_url=server.url,
                credentials={},
            )
    message = str(excinfo.value)
    assert "Generate New Token" in message
    assert "KAGGLE_API_TOKEN" in message
    assert "KAGGLE_USERNAME" in message
    assert secret not in message
    assert "kaggle.json" not in message.lower()


def test_interrupted_download_is_not_treated_as_complete(tmp_path: Path) -> None:
    payload = _casia_zip_bytes()
    with _DownloadServer(payload, truncate_first=32) as server:
        with pytest.raises(DatasetDownloadError):
            ensure_casia_images(
                "colab",
                None,
                tmp_path,
                download_url=server.url,
                credentials={},
            )
        partial = tmp_path / "casia-dataset.zip.partial"
        target = tmp_path / "casia-dataset"
        assert partial.is_file()
        assert not casia_download_ready(target)
        assert resolve_kaggle_or_local_images("colab", None, tmp_path) is None

        root = ensure_casia_images(
            "colab",
            None,
            tmp_path,
            download_url=server.url,
            credentials={},
        )
    assert casia_download_ready(root)
    assert find_casia_dirs(root)["tp_dir"] is not None
    assert any(req["range"].startswith("bytes=") for req in server.requests)


def test_reuse_completed_download_and_legacy_extract(tmp_path: Path) -> None:
    payload = _casia_zip_bytes()
    with _DownloadServer(payload) as server:
        first = ensure_casia_images(
            "colab", None, tmp_path, download_url=server.url, credentials={}
        )
        hits = len(server.requests)
        second = ensure_casia_images(
            "colab", None, tmp_path, download_url=server.url, credentials={}
        )
    assert first == second
    assert len(server.requests) == hits

    legacy = tmp_path / "legacy" / "casia-dataset" / "CASIA2" / "Tp"
    legacy.mkdir(parents=True)
    (legacy / "Tp_D_CRN_M_N_pla00001_nat00001_10001.jpg").write_bytes(b"tp")
    reused = resolve_kaggle_or_local_images("local", None, tmp_path / "legacy")
    assert reused == tmp_path / "legacy" / "casia-dataset"


def test_data_root_and_kaggle_attached_dataset_are_unchanged(tmp_path: Path) -> None:
    local_root = make_synthetic_casia(tmp_path / "local", n_groups=2, image_size=32)
    assert resolve_kaggle_or_local_images("colab", local_root, tmp_path) == local_root
    assert (
        ensure_casia_images("colab", local_root, tmp_path / "unused", credentials={})
        == local_root
    )

    inputs = tmp_path / "kaggle-input"
    make_synthetic_casia(inputs / "casia-dataset", n_groups=2, image_size=32)
    chosen = resolve_kaggle_or_local_images("kaggle", None, tmp_path, kaggle_input=inputs)
    assert chosen == inputs / "casia-dataset"


def test_safe_extract_rejects_zip_slip(tmp_path: Path) -> None:
    zip_path = tmp_path / "slip.zip"
    zip_path.write_bytes(_casia_zip_bytes(slip=True))
    with pytest.raises(DatasetDownloadError, match="unsafe path"):
        safe_extract_zip(zip_path, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_credentials_are_loaded_without_writing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kaggle_dir = tmp_path / ".kaggle"
    kaggle_dir.mkdir()
    (kaggle_dir / "access_token").write_text("file-token\n", encoding="utf-8")
    (kaggle_dir / "kaggle.json").write_text(
        json.dumps({"username": "file-user", "key": "file-key"}),
        encoding="utf-8",
    )
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    loaded = load_kaggle_credentials(
        {"KAGGLE_API_TOKEN": "secret-token"},
        kaggle_dir=kaggle_dir,
    )
    assert loaded["KAGGLE_API_TOKEN"] == "secret-token"
    headers = kaggle_auth_headers(loaded)
    assert headers["Authorization"] == "Bearer secret-token"
    written = list(tmp_path.rglob("*"))
    assert all("secret-token" not in p.read_text(encoding="utf-8") for p in written if p.is_file())

    message = download_error_message("HTTP 403")
    assert "secret-token" not in message
    assert "Generate New Token" in message


def test_unreadable_credential_files_do_not_block_public_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kaggle_dir = tmp_path / ".kaggle"
    kaggle_dir.mkdir()
    (kaggle_dir / "access_token").write_bytes(b"\xff\xfe not-utf8")
    (kaggle_dir / "kaggle.json").write_bytes(b"\xff\xfe not-json")
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    loaded = load_kaggle_credentials(kaggle_dir=kaggle_dir)
    assert loaded == {}

    payload = _casia_zip_bytes()
    with _DownloadServer(payload) as server:
        root = ensure_casia_images(
            "local",
            None,
            tmp_path / "data",
            download_url=server.url,
            credentials=loaded,
        )
    assert find_casia_dirs(root)["tp_dir"] is not None


def test_auth_fallback_resumes_partial_download(tmp_path: Path) -> None:
    payload = _casia_zip_bytes()
    with _DownloadServer(payload, truncate_first=32) as server:
        root = ensure_casia_images(
            "colab",
            None,
            tmp_path,
            download_url=server.url,
            credentials={"KAGGLE_API_TOKEN": "unit-test-token"},
        )
    assert find_casia_dirs(root)["tp_dir"] is not None
    assert any(req["authorization"].startswith("Bearer ") for req in server.requests)
    assert any(req["range"].startswith("bytes=") for req in server.requests)


def test_complete_partial_archive_handles_http_416(tmp_path: Path) -> None:
    payload = _casia_zip_bytes()
    (tmp_path / "casia-dataset.zip.partial").write_bytes(payload)
    with _DownloadServer(payload) as server:
        root = ensure_casia_images(
            "colab",
            None,
            tmp_path,
            download_url=server.url,
            credentials={},
        )
    assert casia_download_ready(root)
    assert find_casia_dirs(root)["tp_dir"] is not None
    assert any(req["range"].startswith("bytes=") for req in server.requests)


def test_partial_marker_blocks_reuse(tmp_path: Path) -> None:
    target = tmp_path / "casia-dataset"
    tp = target / "CASIA2" / "Tp"
    tp.mkdir(parents=True)
    (tp / "Tp_D_CRN_M_N_pla00001_nat00001_10001.jpg").write_bytes(b"tp")
    (target / DOWNLOAD_MARKER).write_text("ok\n", encoding="utf-8")
    (tmp_path / "casia-dataset.zip.partial").write_bytes(b"partial")
    assert not casia_download_ready(target)
