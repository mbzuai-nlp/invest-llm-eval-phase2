"""Execute predicted and gold SQL on SQLite with the official BIRD semantics.

The official evaluator (bird-bench/mini_dev ``evaluation_ex.execute_model``) runs the prediction and
then the gold query on one connection inside a single ``func_timeout(meta_time_out)`` window and scores
``set(pred_rows) == set(gold_rows)``; any error or timeout scores 0, and an empty prediction is executed
(it returns no rows, so it matches an empty gold result). ``run_pair`` reproduces that with one deadline,
enforced by a SQLite progress handler. Databases are opened read-only and immutable, so they are never
written, and write/DDL SQL is not executed at all.

Model SQL runs in a separate process (``IsolatedWorker``) with an address-space limit, so a runaway
query cannot take down the caller (for the BIRD task, the lm-eval process that holds the generations).
"""

from __future__ import annotations

import multiprocessing as mp
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .guard import is_write_op


DEFAULT_TIMEOUT = 30.0
DEFAULT_MEM_GB = 16.0


@dataclass(frozen=True)
class PairResult:
    ex: int
    status: str  # ok | timeout | error | blocked
    error: str | None = None


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    uri = Path(db_path).resolve().as_uri() + "?mode=ro&immutable=1"
    return sqlite3.connect(uri, uri=True)


def fetch_all(db_path: str | Path, sql: str) -> list[tuple]:
    """Run one trusted query (schema reads, gold-only checks)."""
    conn = connect_readonly(db_path)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def run_pair(
    db_path: str, pred_sql: str, gold_sql: str, timeout: float = DEFAULT_TIMEOUT
) -> PairResult:
    """Prediction then gold on one connection under one deadline; 1 if the row sets are equal."""
    if is_write_op(pred_sql):
        return PairResult(0, "blocked")
    deadline = time.monotonic() + timeout
    try:
        conn = connect_readonly(db_path)
    except Exception as e:  # noqa: BLE001  (any failure scores 0, as officially)
        return PairResult(0, "error", f"connect: {e}")
    conn.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
    try:
        cur = conn.cursor()
        cur.execute(pred_sql)
        pred = cur.fetchall()
        cur.execute(gold_sql)
        gold = cur.fetchall()
        same = set(pred) == set(gold)
    except Exception as e:  # noqa: BLE001  (any failure scores 0, as officially)
        if time.monotonic() > deadline:
            return PairResult(0, "timeout")
        return PairResult(0, "error", f"{type(e).__name__}: {str(e)[:200]}")
    finally:
        conn.close()
    if time.monotonic() > deadline:
        return PairResult(0, "timeout")
    return PairResult(int(same), "ok")


def _limit_memory(mem_gb: float | None) -> None:
    if not mem_gb:
        return
    try:
        import resource

        limit = int(mem_gb * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, ValueError, OSError):
        pass


def _worker_loop(conn, mem_gb: float | None) -> None:
    _limit_memory(mem_gb)
    while True:
        try:
            job = conn.recv()
        except (EOFError, OSError):
            return
        if job is None:
            return
        conn.send(run_pair(*job))


class IsolatedWorker:
    """One child process (spawn) that runs ``run_pair`` jobs; restarted if it dies or hangs."""

    def __init__(self, mem_gb: float | None = DEFAULT_MEM_GB, grace: float = 30.0):
        self.mem_gb, self.grace = mem_gb, grace
        self._proc = self._conn = None

    def _start(self) -> None:
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(
            target=_worker_loop, args=(child, self.mem_gb), daemon=True
        )
        self._proc.start()
        child.close()

    def run(
        self, db_path, pred_sql: str, gold_sql: str, timeout: float = DEFAULT_TIMEOUT
    ) -> PairResult:
        if self._proc is None or not self._proc.is_alive():
            self._start()
        try:
            self._conn.send((str(db_path), pred_sql, gold_sql, timeout))
            if self._conn.poll(timeout + self.grace):
                return self._conn.recv()
        except (EOFError, OSError, BrokenPipeError):
            pass
        self.close()
        return PairResult(0, "error", "worker died or did not answer")

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._conn.send(None)
            except (OSError, BrokenPipeError):
                pass
            self._proc.join(1)
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join(5)
        self._proc = self._conn = None


def run_pairs(
    jobs: list[tuple[str, str, str]],
    workers: int = 16,
    timeout: float = DEFAULT_TIMEOUT,
    mem_gb: float | None = DEFAULT_MEM_GB,
) -> list[PairResult]:
    """Run ``(db_path, pred_sql, gold_sql)`` jobs on ``workers`` isolated processes; results keep job order."""
    results: list[PairResult | None] = [None] * len(jobs)
    todo = iter(enumerate(jobs))
    lock = threading.Lock()

    def drive() -> None:
        worker = IsolatedWorker(mem_gb)
        try:
            while True:
                with lock:
                    nxt = next(todo, None)
                if nxt is None:
                    return
                i, (db, pred, gold) = nxt
                results[i] = worker.run(db, pred, gold, timeout)
        finally:
            worker.close()

    threads = [
        threading.Thread(target=drive, daemon=True)
        for _ in range(max(1, min(workers, len(jobs))))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results  # type: ignore[return-value]
