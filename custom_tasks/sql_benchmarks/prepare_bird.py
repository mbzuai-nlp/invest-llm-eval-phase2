"""Prepare BIRD dev (release 20240627) for the ``bird_dev_20240627`` task.

Downloads the official ``dev.zip`` (verified by sha256), extracts the questions, gold SQL and the 11
SQLite databases, and writes ``bird/prompts_dev_20240627.jsonl`` (one record per question, prompt
built exactly as the official mini_dev client builds it). Stdlib only.

    python lm_eval/tasks/sql_benchmarks/prepare_bird.py [--data_root DIR] [--zip PATH] [--download_only]

``--download_only`` stops after the download (for hosts without internet access, run it first
elsewhere); ``--zip`` uses an already-downloaded ``dev.zip``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from sqlbench import bird_prompt, fetch, paths


URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
ZIP_SHA256 = "cdd6d19faeb45a23970b98d3ef6c40a87987c95459c2cf12076897a60cf5a630"
ZIP_SIZE = 346207293
FILE_SHA256 = {
    "dev.json": "630272f2b1c44d8cef2c3b246f623355cf0bbc1e832c81061df895530dfc2f06",
    "dev.sql": "42087d70ed96496b2746a7453e530155076564df127acd1e87d5fa710b6a3805",
    "dev_tables.json": "35e7f73f2bc3a3bc4def9466215f7617ff8b37e9b2837f03539a42c9e9c69d97",
}
DBS = [
    "california_schools", "card_games", "codebase_community", "debit_card_specializing", "european_football_2",
    "financial", "formula_1", "student_club", "superhero", "thrombosis_prediction", "toxicology",
]  # fmt: skip


def build_prompts(dev_dir: Path, out: Path) -> int:
    dev = json.loads((dev_dir / "dev.json").read_text())
    gold = (dev_dir / "dev.sql").read_text().splitlines()
    assert len(dev) == len(gold) == bird_prompt.N_QUESTIONS, (len(dev), len(gold))
    db_root = dev_dir / "dev_databases"
    schemas: dict[str, str] = {}
    rows = []
    for idx, d in enumerate(dev):
        sql, db = gold[idx].split("\t")
        assert db == d["db_id"], (idx, db, d["db_id"])
        if db not in schemas:
            schemas[db] = bird_prompt.schema_prompt(bird_prompt.db_file(db_root, db))
        rows.append(
            {
                "idx": idx,
                "question_id": d["question_id"],
                "db_id": db,
                "difficulty": d["difficulty"],
                "question": d["question"],
                "evidence": d["evidence"],
                "gold_sql": sql,
                "prompt": bird_prompt.combined_prompt(
                    schemas[db], d["question"], d["evidence"]
                ),
            }
        )
    return paths.write_jsonl(out, rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--data_root", default=None, help=f"default: ${paths.ENV} or {paths.DEFAULT_ROOT}"
    )
    ap.add_argument(
        "--zip", default=None, help="use this local dev.zip instead of downloading"
    )
    ap.add_argument("--download_only", action="store_true")
    a = ap.parse_args(argv)
    root = paths.data_root(a.data_root)
    zip_path = fetch.local_or_download(
        a.zip, URL, root / "downloads" / "bird_dev.zip", ZIP_SHA256, ZIP_SIZE
    )
    if a.download_only:
        print(f"downloaded {zip_path}")
        return

    bird = root / "bird"
    dev_dir = root / bird_prompt.DEV_DIR
    inner = bird / "dev_20240627" / "dev_databases.zip"
    members = [f"dev_20240627/{n}" for n in (*FILE_SHA256, "dev_databases.zip")]
    fetch.safe_extract(zip_path, bird, members)
    for name, sha in FILE_SHA256.items():
        fetch.verify(dev_dir / name, sha)
    fetch.safe_extract(inner, dev_dir)
    inner.unlink()
    missing = [
        db
        for db in DBS
        if not bird_prompt.db_file(dev_dir / "dev_databases", db).exists()
    ]
    if missing:
        raise SystemExit(f"databases missing after extraction: {missing}")

    n = build_prompts(dev_dir, root / bird_prompt.PROMPTS_FILE)
    manifest = {
        "benchmark": "bird_dev_20240627",
        "source": URL,
        "zip_sha256": ZIP_SHA256,
        "files_sha256": FILE_SHA256,
        "prompts": str(bird_prompt.PROMPTS_FILE),
        "prompts_sha256": paths.sha256_file(root / bird_prompt.PROMPTS_FILE),
        "n": n,
    }
    (bird / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
