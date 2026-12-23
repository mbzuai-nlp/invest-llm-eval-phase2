"""Prepare BIRD Mini-Dev for the sql_conversion_* tasks.

Downloads the official ``minidev.zip`` (SQLite databases plus MySQL and PostgreSQL dumps; verified by
sha256) and the canonical gold SQL of the three dialects from HF ``birdsql/bird_mini_dev`` at a pinned
revision, then writes ``minidev/conversion/<direction>.jsonl`` (6 directions x 500 prompts). Build the
MySQL 8.4 and PostgreSQL 14 datadirs for scoring with ``engines/build_datadir.sh minidev-mysql`` and
``engines/build_datadir.sh minidev-pg``. Needs ``huggingface_hub``.

    python lm_eval/tasks/sql_benchmarks/prepare_minidev.py [--data_root DIR] [--zip PATH] [--download_only]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from sqlbench import conversion_prompt as cp, fetch, paths


URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"
ZIP_SHA256 = "cc48ba16838204e4e214512030cb572eeb5f7bcdd999bae4b9b6ff12ec13b92f"
ZIP_SIZE = 800943648
HF_REPO, HF_REV = "birdsql/bird_mini_dev", "f65faf4ae3b638c1fa6df1d3370c8d92c8366301"
HF_SHA256 = {
    "sqlite": "88ceb0710163cae46a256ecea8f0a8c98286599530b60587fda5c3cfe57d45d2",
    "mysql": "858aa16b97a05c8d6d8d448c081870c74958118ed22e2925a2feb0ee35c40920",
    "postgresql": "7fa740ef9225389cff6c34432120e8325d0ca3008d73db1ae38731234bc10da7",
}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--data_root", default=None, help=f"default: ${paths.ENV} or {paths.DEFAULT_ROOT}"
    )
    ap.add_argument(
        "--zip", default=None, help="use this local minidev.zip instead of downloading"
    )
    ap.add_argument("--download_only", action="store_true")
    a = ap.parse_args(argv)
    root = paths.data_root(a.data_root)
    zip_path = fetch.local_or_download(
        a.zip, URL, root / "downloads" / "minidev.zip", ZIP_SHA256, ZIP_SIZE
    )
    gold_files = {
        d: fetch.hf_file(
            HF_REPO, f"data/{cp.HF_FILES[d]}-00000-of-00001.json", HF_REV, HF_SHA256[d]
        )
        for d in cp.DIALECTS
    }
    if a.download_only:
        print(f"downloaded {zip_path} and {len(gold_files)} gold files")
        return

    base = root / "minidev"
    minidev = base / "minidev"
    if not (minidev / "MINIDEV_postgresql" / "BIRD_dev.sql").exists():
        fetch.safe_extract(zip_path, base)
    gold = {d: cp.load_gold(p) for d, p in gold_files.items()}
    docs = cp.build_docs(gold, cp.schemas(minidev))
    out = base / "conversion"
    out.mkdir(parents=True, exist_ok=True)
    counts = {
        d: paths.write_jsonl(out / f"{d}.jsonl", rows) for d, rows in docs.items()
    }
    manifest = {"benchmark": "sql_conversion", "source": URL, "zip_sha256": ZIP_SHA256,
                "gold": f"{HF_REPO}@{HF_REV}", "gold_sha256": HF_SHA256, "prompts": counts}  # fmt: skip
    (base / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
