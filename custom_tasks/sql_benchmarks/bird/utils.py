"""BIRD dev 20240627: loader and in-task scoring.

In-task EX uses the answer exactly as the harness passes it (no recovery of answers from models that
skipped thinking, no end-of-turn truncation). The reference numbers come from ``rescore.py bird``,
which applies both; see the README.
"""

from __future__ import annotations

import os
from collections import defaultdict

import datasets

# Standalone: use the `sqlbench` package next to this task (../sqlbench), so the task works from any
# lm-eval checkout with just `--include_path`, not only when it sits inside lm_eval/tasks/.
import pathlib as _pathlib
import sys as _sys

_SQL_BENCHMARKS_DIR = str(_pathlib.Path(__file__).resolve().parent.parent)
if _SQL_BENCHMARKS_DIR not in _sys.path:
    _sys.path.insert(0, _SQL_BENCHMARKS_DIR)

from sqlbench import (  # noqa: E402
    bird_prompt,
    extract,
    localcopy,
    paths,
    sqlite_exec,
)


_WORKER: sqlite_exec.IsolatedWorker | None = None
_DB_ROOT = None


def load(sqlb_data_root: str | None = None, **kwargs) -> dict:
    root = paths.data_root(sqlb_data_root)
    prompts = paths.require(root / bird_prompt.PROMPTS_FILE, "prepare_bird.py")
    rows = paths.read_jsonl(prompts)
    if len(rows) != bird_prompt.N_QUESTIONS:
        raise ValueError(
            f"{prompts} has {len(rows)} records, expected {bird_prompt.N_QUESTIONS}"
        )
    db_root = root / bird_prompt.DEV_DIR / "dev_databases"
    for db in sorted({r["db_id"] for r in rows}):
        paths.require(bird_prompt.db_file(db_root, db), "prepare_bird.py")
    return {"test": datasets.Dataset.from_list(rows)}


def _execute(db_id: str, pred_sql: str, gold_sql: str) -> int:
    global _WORKER, _DB_ROOT
    if os.environ.get("SQL_BENCHMARKS_INTASK_EXEC", "1") == "0":
        return 0
    if _WORKER is None:
        _WORKER = sqlite_exec.IsolatedWorker()
    if _DB_ROOT is None:
        src = paths.data_root() / bird_prompt.DEV_DIR / "dev_databases"
        _DB_ROOT = localcopy.local_db_root(src, "bird_dev_20240627")
    db = bird_prompt.db_file(_DB_ROOT, db_id)
    return _WORKER.run(db, pred_sql, gold_sql, sqlite_exec.DEFAULT_TIMEOUT).ex


def process_results(doc: dict, results: list[str]) -> dict:
    answer = results[0] if results else ""
    lenient = extract.bird_sql(answer, "lenient")
    ex = _execute(doc["db_id"], lenient, doc["gold_sql"])
    pair = (doc["difficulty"], ex)
    return {
        "ex": ex,
        "ex_simple": pair,
        "ex_moderate": pair,
        "ex_challenging": pair,
        "sql_extracted": int(bool(lenient)),
        "sql_extracted_official_stop": int(
            bool(extract.bird_sql(answer, "official_stop"))
        ),
        "missing": int(not answer.strip()),
    }


def _by_difficulty(items: list[tuple[str, int]], level: str) -> float:
    acc = defaultdict(list)
    for difficulty, ex in items:
        acc[difficulty].append(ex)
    vals = acc.get(level, [])
    return sum(vals) / len(vals) if vals else float("nan")


def agg_simple(items):
    return _by_difficulty(items, "simple")


def agg_moderate(items):
    return _by_difficulty(items, "moderate")


def agg_challenging(items):
    return _by_difficulty(items, "challenging")
