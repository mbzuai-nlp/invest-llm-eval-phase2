"""Write normalised FinDVer JSONL files for lm-eval.

The raw testmini.json cannot be loaded by HF `datasets`: testmini rows have
different schemas per subset (numeric rows: `explaination` [sic],
`python_calculation`, `execution_result` of mixed type; knowledge rows: `knowledge`).
This keeps only the fields the task uses, with one schema for all rows.

Usage:  python prepare_data.py   (writes data/test.jsonl, data/testmini.jsonl)
"""

import json
import os

SRC = "/lustre/scratch/shared-folders/investllm-project/data/benchmarks/findver/raw"
DST = "/lustre/scratch/shared-folders/investllm-project/data/benchmarks/findver/prepared"


def _as_bool(x):
    return x if isinstance(x, bool) else str(x).strip().lower() == "true"


def main():
    os.makedirs(DST, exist_ok=True)
    for split in ("testmini", "test"):
        rows = json.load(open(os.path.join(SRC, f"{split}.json")))
        with open(os.path.join(DST, f"{split}.jsonl"), "w") as f:
            for r in rows:
                expl = r.get("explanation") or r.get("explaination") or ""
                f.write(json.dumps({
                    "example_id": r["example_id"],
                    "subset": r["subset"],
                    "split": r["split"],
                    "statement": r["statement"],
                    "entailment_label": _as_bool(r["entailment_label"]),
                    "relevant_context": [int(i) for i in r["relevant_context"]],
                    "report": r["report"],
                    # gold explanation, for reading logs only (never shown to the model)
                    "explanation": expl if isinstance(expl, str) else "\n".join(expl),
                }) + "\n")
        print(f"{split}: {len(rows)} rows -> {DST}/{split}.jsonl")


if __name__ == "__main__":
    main()
