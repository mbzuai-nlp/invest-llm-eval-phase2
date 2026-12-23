"""Prepare full BEAVER (7,978 questions; splits dw, dw_real, nova, neutron) for the beaver_* tasks.

  1. questions and tables from the gated HF datasets ``beaverbench/beaver-query`` and
     ``beaverbench/beaver-table`` at pinned revisions (accept the terms on the dataset pages first;
     the token is taken from the usual HF locations and never printed);
  2. the per-split one-shot examples and query-structure templates from github.com/beaverbench/beaver
     at the pinned commit (downloaded, not redistributed);
  3. prompts for the three oracle configurations (gold tables, setting 1, setting 2) under
     ``beaver/prompts/<config>/<split>.jsonl`` plus ``<split>.oneshot.json``;
  4. the MySQL dumps from ``beaver_db.zip`` under ``beaver/dumps/`` (build the MySQL 9.3 datadir from
     them with ``engines/build_datadir.sh beaver``).

Needs ``datasets``, ``huggingface_hub`` and exactly pandas 3.0.3 + tabulate 0.10.0, the versions our
reference prompts were rendered with (``DataFrame.to_markdown`` output differs between versions).

    python lm_eval/tasks/sql_benchmarks/prepare_beaver.py [--data_root DIR] [--skip_dumps]
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from sqlbench import beaver_prompt as bp, fetch, paths


QUERY_REPO, QUERY_REV = (
    "beaverbench/beaver-query",
    "3c8eb607ee2b7709ad4b1d53243e04af1b9eda4b",
)
TABLE_REPO, TABLE_REV = (
    "beaverbench/beaver-table",
    "86f2c4ec45990ac30677dfdfec9826f28171000a",
)
DB_ZIP_SHA256 = "818ffd77b7ffe4ff3588f3c3d228bd52f673b2be14a8e355f830522d87c28aa1"
GITHUB_REV = "5a6509f6252a65265d3f4e38522c75823d128a62"
GITHUB_RAW = f"https://raw.githubusercontent.com/beaverbench/beaver/{GITHUB_REV}/data"
GITHUB_FILES = {  # path under data/ -> sha256
    "dw/example.json": "2df6a42f32fea751ffa8eff8bb5ecb0e6771fee29a22128148409d08c2d32736",
    "dw_real/example.json": "2df6a42f32fea751ffa8eff8bb5ecb0e6771fee29a22128148409d08c2d32736",
    "nova/example.json": "48203d01fa78afa7b5d5d44d65e24a1f5436e230d392debb41cc55a098f9da89",
    "neutron/example.json": "83998261ffb2cb7c9f2c983556f76b4cda57da49a4d3ec2f8a56dfa611baa7d9",
    "template_structure.json": "d0bd7ed6cd726b5b8cece237cec0f0159ea64c9d5c99e2be18c38da42b1f0185",
}
COUNTS = {"dw": 5787, "dw_real": 121, "nova": 1053, "neutron": 1017}


def check_versions(allow_other: bool) -> None:
    bad = {k: version(k) for k, v in bp.RENDER_VERSIONS.items() if version(k) != v}
    if bad and not allow_other:
        raise SystemExit(
            f"BEAVER prompts must be rendered with {bp.RENDER_VERSIONS}, found {bad}. "
            "Use an environment with those versions (or --allow_other_versions to build non-reference prompts)."
        )


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=4, ensure_ascii=False), encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--data_root", default=None, help=f"default: ${paths.ENV} or {paths.DEFAULT_ROOT}"
    )
    ap.add_argument(
        "--skip_dumps", action="store_true", help="do not fetch/unzip beaver_db.zip"
    )
    ap.add_argument("--allow_other_versions", action="store_true")
    a = ap.parse_args(argv)
    check_versions(a.allow_other_versions)
    import datasets

    root = paths.data_root(a.data_root)
    raw = root / "beaver" / "raw"

    for rel, sha in GITHUB_FILES.items():
        fetch.download(f"{GITHUB_RAW}/{rel}", raw / rel, sha)
    structures = json.loads((raw / "template_structure.json").read_text())

    query_ds = datasets.load_dataset(QUERY_REPO, revision=QUERY_REV)
    table_ds = datasets.load_dataset(TABLE_REPO, revision=TABLE_REV)
    report = {"query": f"{QUERY_REPO}@{QUERY_REV}", "table": f"{TABLE_REPO}@{TABLE_REV}",
              "github": f"beaverbench/beaver@{GITHUB_REV}", "render_versions": {k: version(k) for k in bp.RENDER_VERSIONS},
              "splits": {}}  # fmt: skip
    for split in bp.SPLITS:
        queries = bp.convert_queries(list(query_ds[split]))
        corpus = bp.convert_tables(list(table_ds[bp.TABLE_SOURCE[split]]))
        if len(queries) != COUNTS[split]:
            raise SystemExit(
                f"{split}: {len(queries)} questions, expected {COUNTS[split]}"
            )
        save_json(queries, raw / split / "dev.json")
        save_json(corpus, raw / split / "dev_tables.json")
        example = json.loads((raw / split / "example.json").read_text())
        report["splits"][split] = {"questions": len(queries), "tables": len(corpus)}
        for config in bp.CONFIGS:
            docs, shot = bp.build_split(
                config, split, queries, corpus, example, structures
            )
            out = root / "beaver" / "prompts" / config
            out.mkdir(parents=True, exist_ok=True)
            paths.write_jsonl(out / f"{split}.jsonl", docs)
            (out / f"{split}.oneshot.json").write_text(
                json.dumps(shot, ensure_ascii=False), encoding="utf-8"
            )
        print(f"[{split}] {len(queries)} questions, {len(corpus)} tables", flush=True)

    if not a.skip_dumps:
        zip_path = fetch.hf_file(TABLE_REPO, "beaver_db.zip", TABLE_REV, DB_ZIP_SHA256)
        names = [f"beaver_db/{db}.sql" for db in ("dw", "neutron", "nova")]
        fetch.safe_extract(zip_path, root / "beaver" / "dumps", names)
        report["dumps"] = names
    (root / "beaver" / "MANIFEST.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
