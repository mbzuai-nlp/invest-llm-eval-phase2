"""BEAVER (oracle configurations): loader and in-task metrics.

One task per configuration covers all four splits (dw, dw_real, nova, neutron; 7,978 questions).
Each split has its own one-shot example, kept in the ``oneshot`` split (one row per BEAVER split) and
picked per question by ``task.BeaverTask``.

Execution accuracy needs a MySQL 9.3 server with the BEAVER databases, so it is computed by
``rescore.py beaver`` from the samples file; the task itself only reports whether an SQL statement
could be extracted with the official ``<ans>`` rule.
"""

from __future__ import annotations

import json

import datasets

from lm_eval.tasks.sql_benchmarks.sqlbench import beaver_prompt, extract, paths


def load(sqlb_config: str, sqlb_data_root: str | None = None, **kwargs) -> dict:
    if sqlb_config not in beaver_prompt.CONFIGS:
        raise ValueError(f"unknown BEAVER configuration {sqlb_config!r}")
    root = paths.data_root(sqlb_data_root) / "beaver" / "prompts" / sqlb_config
    docs, shots = [], []
    for split in beaver_prompt.SPLITS:
        docs += paths.read_jsonl(
            paths.require(root / f"{split}.jsonl", "prepare_beaver.py")
        )
        shot = json.loads(
            paths.require(
                root / f"{split}.oneshot.json", "prepare_beaver.py"
            ).read_text()
        )
        shots.append({"split": split, **shot})
    return {
        "test": datasets.Dataset.from_list(docs),
        "oneshot": datasets.Dataset.from_list(shots),
    }


def process_results(doc: dict, results: list[str]) -> dict:
    answer = results[0] if results else ""
    return {
        "sql_extracted": int(bool(extract.beaver_official(answer))),
        "missing": int(not answer.strip()),
    }
