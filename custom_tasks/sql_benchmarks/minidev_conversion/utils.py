"""BIRD Mini-Dev dialect conversion: loader and in-task metrics.

Execution accuracy needs MySQL 8.4 and PostgreSQL 14 servers for most directions, so it is computed
by ``rescore.py conversion`` from the samples file; the task reports whether SQL could be extracted.
"""

from __future__ import annotations

import datasets

from lm_eval.tasks.sql_benchmarks.sqlbench import conversion_prompt, extract, paths


def load(sqlb_direction: str, sqlb_data_root: str | None = None, **kwargs) -> dict:
    if sqlb_direction not in conversion_prompt.DIRECTIONS:
        raise ValueError(f"unknown direction {sqlb_direction!r}")
    path = (
        paths.data_root(sqlb_data_root)
        / "minidev"
        / "conversion"
        / f"{sqlb_direction}.jsonl"
    )
    rows = paths.read_jsonl(paths.require(path, "prepare_minidev.py"))
    if len(rows) != conversion_prompt.N_QUESTIONS:
        raise ValueError(
            f"{path} has {len(rows)} records, expected {conversion_prompt.N_QUESTIONS}"
        )
    return {"test": datasets.Dataset.from_list(rows)}


def process_results(doc: dict, results: list[str]) -> dict:
    answer = results[0] if results else ""
    return {
        "sql_extracted": int(bool(extract.conversion_sql(answer))),
        "missing": int(not answer.strip()),
    }
