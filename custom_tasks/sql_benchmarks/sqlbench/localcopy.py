"""Node-local copies of SQLite databases.

Queries over a network filesystem (Lustre here) can be an order of magnitude slower than over local
disk (BIRD gold query 646: about 40 s vs 4.4 s for prediction + gold), which turns correct predictions
into timeouts under the 30 s limit. The official scorer is meant to run on local files, and our
reference scores were computed on node-local copies, so both the BIRD task and the rescoring script
execute on a copy made once per node and reused while the source files are unchanged.

``SQL_BENCHMARKS_LOCAL_COPY=0`` disables copying; ``SQL_BENCHMARKS_LOCAL_DIR`` sets the location
(default ``<tempdir>/sqlbench-<uid>``).
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import tempfile
from pathlib import Path


def _manifest(src: Path) -> list[list]:
    return [
        [str(p.relative_to(src)), p.stat().st_size, p.stat().st_mtime_ns]
        for p in sorted(src.rglob("*.sqlite"))
    ]


def local_db_root(src: str | os.PathLike, tag: str) -> Path:
    """Return a node-local copy of the ``*.sqlite`` files under ``src`` (same relative layout)."""
    src = Path(src).resolve()
    if os.environ.get("SQL_BENCHMARKS_LOCAL_COPY", "1") == "0":
        return src
    base = Path(
        os.environ.get("SQL_BENCHMARKS_LOCAL_DIR")
        or Path(tempfile.gettempdir()) / f"sqlbench-{os.getuid()}"
    )
    dest = base / tag
    base.mkdir(parents=True, exist_ok=True)
    want = _manifest(src)
    marker = dest / ".copied.json"
    with open(base / f".{tag}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists() and json.loads(marker.read_text()) == want:
            return dest
        tmp = base / f".{tag}.partial-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        for rel, _, _ in want:
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / rel, tmp / rel)
        (tmp / ".copied.json").write_text(json.dumps(want))
        shutil.rmtree(dest, ignore_errors=True)
        tmp.rename(dest)
        print(
            f"[sqlbench] copied {len(want)} databases from {src} to {dest}", flush=True
        )
    return dest
