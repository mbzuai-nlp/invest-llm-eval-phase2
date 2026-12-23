"""Downloads with hash checks, gated Hugging Face files, and safe zip extraction."""

from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

from .paths import sha256_file


class ChecksumError(RuntimeError):
    pass


def verify(path: Path, sha256: str | None, size: int | None = None) -> None:
    if size is not None and path.stat().st_size != size:
        raise ChecksumError(f"{path}: size {path.stat().st_size} != expected {size}")
    if sha256 is not None:
        got = sha256_file(path)
        if got != sha256:
            raise ChecksumError(f"{path}: sha256 {got} != expected {sha256}")


def download(
    url: str,
    dest: Path,
    sha256: str | None = None,
    size: int | None = None,
    timeout: float = 120,
) -> Path:
    """Fetch ``url`` to ``dest`` (resuming a ``.partial`` file) and verify it. Reuses a verified ``dest``."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        verify(dest, sha256, size)
        return dest
    tmp = dest.with_name(dest.name + ".partial")
    have = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    req = urllib.request.Request(url, headers=headers)  # noqa: S310  (fixed https URLs)
    print(
        f"[download] {url} -> {dest}" + (f" (resuming at {have} B)" if have else ""),
        flush=True,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310  (fixed https URLs)
        mode = "ab" if have and resp.status == 206 else "wb"
        with open(tmp, mode) as f:
            shutil.copyfileobj(resp, f, length=1 << 22)
    verify(tmp, sha256, size)
    tmp.replace(dest)
    return dest


def local_or_download(
    local: str | None, url: str, dest: Path, sha256: str | None, size: int | None = None
) -> Path:
    """Use a local copy (still verified) when given, else download."""
    if local:
        p = Path(local)
        verify(p, sha256, size)
        return p
    return download(url, dest, sha256, size)


def hf_file(
    repo_id: str, filename: str, revision: str, sha256: str | None = None
) -> Path:
    """Path of one file of a (possibly gated) HF dataset repo at a pinned revision.

    The token comes from the usual places (``HF_TOKEN``, ``HF_TOKEN_PATH`` or ``$HF_HOME/token``);
    this code never reads or prints it.
    """
    from huggingface_hub import hf_hub_download

    try:
        path = Path(
            hf_hub_download(repo_id, filename, repo_type="dataset", revision=revision)
        )
    except Exception as e:  # gated repo without accepted terms, or no token
        raise RuntimeError(
            f"could not fetch {repo_id}/{filename}@{revision}: {e}\n"
            "For gated datasets, accept the terms on the dataset page and log in (huggingface-cli login), "
            "or point HF_HOME / HF_TOKEN_PATH at a token that has access."
        ) from e
    verify(path, sha256)
    return path


def safe_extract(
    zip_path: Path, dest: Path, members: list[str] | None = None
) -> list[Path]:
    """Extract ``members`` (default: all, minus macOS metadata) refusing absolute or ``..`` paths."""
    dest = Path(dest)
    out = []
    with zipfile.ZipFile(zip_path) as z:
        names = members or [
            n
            for n in z.namelist()
            if not n.startswith("__MACOSX/") and not n.endswith(".DS_Store")
        ]
        for name in names:
            target = (dest / name).resolve()
            if (
                os.path.isabs(name)
                or ".." in Path(name).parts
                or not str(target).startswith(str(dest.resolve()))
            ):
                raise RuntimeError(f"unsafe path in {zip_path}: {name}")
            if name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 22)
            out.append(target)
    return out
