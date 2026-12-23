"""Build the two lm-eval data files from the raw DG-Evidence-750 release.

  data/pairs.jsonl  - 750 rows, one per (claim, passage) pair  -> dg_evidence_pair
  data/pools.jsonl  - 150 rows, one per claim with its 5 passages -> dg_evidence_rank

All files live in the shared data folder (DATA_DIR below), not next to this script.
Raw file: data/raw/dg-evidence-750.jsonl (see data/raw/SOURCE.txt for commit + sha256).
Passage order inside a pool = order in the raw file (labels are spread evenly over
positions 1-5, so the order leaks nothing).

Usage:  python prepare_data.py
"""

import collections
import json
import os

DATA_DIR = "/lustre/scratch/shared-folders/investllm-project/data/benchmarks/dg_evidence_750/data"
RAW = os.path.join(DATA_DIR, "raw", "dg-evidence-750.jsonl")
LABEL_NAMES = {0: "IRRELEVANT", 1: "INSUFFICIENT", 2: "SUPPORTS", 3: "REFUTES"}


def main():
    rows = [json.loads(line) for line in open(RAW)]
    assert len(rows) == 750, len(rows)

    with open(os.path.join(DATA_DIR, "pairs.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps({
                "item_id": r["item_id"],
                "claim_id": r["claim_id"],
                "claim": r["claim"],
                "claim_date": r["claim_date"],
                "source_title": r["source_title"],
                "domain": r["domain"],
                "source_date": r["source_date"],
                "passage": r["passage"],
                "label": int(r["final_label"]),
                "label_name": LABEL_NAMES[int(r["final_label"])],
            }) + "\n")

    pools = collections.OrderedDict()
    for r in rows:
        pools.setdefault(r["claim_id"], []).append(r)
    with open(os.path.join(DATA_DIR, "pools.jsonl"), "w") as f:
        for cid, ps in pools.items():
            assert len(ps) == 5, (cid, len(ps))
            f.write(json.dumps({
                "claim_id": cid,
                "claim": ps[0]["claim"],
                "claim_date": ps[0]["claim_date"],
                "passages": [{
                    "item_id": p["item_id"],
                    "source_title": p["source_title"],
                    "domain": p["domain"],
                    "source_date": p["source_date"],
                    "passage": p["passage"],
                } for p in ps],
                "labels": [int(p["final_label"]) for p in ps],
                "has_decision_grade": any(int(p["final_label"]) >= 2 for p in ps),
            }) + "\n")
    print(f"pairs: {len(rows)}  pools: {len(pools)}  "
          f"pools with a decision-grade passage: "
          f"{sum(any(int(p['final_label']) >= 2 for p in ps) for ps in pools.values())}")


if __name__ == "__main__":
    main()
