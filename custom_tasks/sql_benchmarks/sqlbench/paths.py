"""Location of the prepared data and small file helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


ENV = "SQL_BENCHMARKS_DATA"
TASK_DIR = Path(__file__).resolve().parent.parent
# Shared InvestLLM copy of the prepared data (BIRD, BEAVER, Mini-Dev, engine dumps).
DEFAULT_ROOT = Path("/lustre/scratch/shared-folders/investllm-project/data/benchmarks/sql_benchmarks")


class MissingDataError(FileNotFoundError):
    """Raised when a prepared file is missing; the message says which prepare script creates it."""


def data_root(override: str | os.PathLike | None = None) -> Path:
    """Prepared-data directory: ``override``, else ``$SQL_BENCHMARKS_DATA``, else ``DEFAULT_ROOT``."""
    root = override or os.environ.get(ENV) or DEFAULT_ROOT
    return Path(root).expanduser().resolve()


def require(path: Path, prepare_script: str) -> Path:
    """Return ``path`` if it exists, else raise with the command that creates it."""
    if not path.exists():
        raise MissingDataError(
            f"{path} not found. Prepare the data with\n"
            f"  python {TASK_DIR / prepare_script} --data_root {data_root()}\n"
            f"(the data directory is ${ENV}, default {DEFAULT_ROOT})."
        )
    return path


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | os.PathLike, rows) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n
