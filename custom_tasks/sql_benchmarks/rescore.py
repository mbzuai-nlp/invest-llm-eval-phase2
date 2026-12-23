r"""Reference scoring of lm-eval samples files for the SQL benchmarks.

Reads the ``samples_<task>_<timestamp>.jsonl`` files written with ``--log_samples``, picks each answer
(recovering outputs of models that never started thinking, see ``sqlbench/answers.py``; optionally
cutting at an end-of-turn token with ``--truncate_at``), extracts the SQL, executes it against the
benchmark's engine and writes ``summary.json`` and ``per_item.jsonl`` to ``--out``.

    python lm_eval/tasks/sql_benchmarks/rescore.py bird       --samples 'RESULTS/samples_bird_dev_20240627_*.jsonl' --out DIR
    bash engines/with_engines.sh beaver-mysql -- \
        python lm_eval/tasks/sql_benchmarks/rescore.py beaver --samples 'RESULTS/samples_beaver_goldtables_*.jsonl' --out DIR
    bash engines/with_engines.sh minidev-mysql,minidev-pg -- \
        python lm_eval/tasks/sql_benchmarks/rescore.py conversion --samples 'RESULTS/samples_sql_conversion_*.jsonl' --out DIR

BIRD needs only the prepared SQLite files. BEAVER needs MySQL 9.3 and pandas 2.2.3 (its official result
comparison depends on pandas' string conversion); conversion needs MySQL 8.4 and PostgreSQL 14 plus
``pymysql`` and ``psycopg2``. ``engines/with_engines.sh`` starts the servers; see the README.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from sqlbench import (
    answers,
    beaver_prompt,
    bird_prompt,
    conversion_prompt,
    extract,
    localcopy,
    paths,
    server_exec,
    sqlite_exec,
)
from sqlbench.guard import is_write_op


# ---------------------------------------------------------------------------------------------- inputs
def load_samples(patterns: list[str]) -> tuple[list[dict], list[str]]:
    files = sorted({f for p in patterns for f in glob.glob(p)})
    if not files:
        raise SystemExit(f"no samples files match {patterns}")
    samples = []
    for f in files:
        samples += paths.read_jsonl(f)
    print(f"read {len(samples)} samples from {len(files)} file(s)", flush=True)
    return samples, files


def gen_info(sample: dict) -> dict:
    m = answers.generation_meta(sample)
    return {
        "gen_tokens": m.get("generated_token_count"),
        "finish_reason": m.get("finish_reason"),
        "think_end_found": m.get("has_think_end_token"),
    }


def pick_answer(sample: dict, a) -> tuple[str, str]:
    source, text = answers.select_answer(sample, recover=not a.no_recover)
    return source, answers.truncate(text, a.truncate_at)


def generation_summary(per_item: list[dict], a) -> dict:
    toks = [r["gen_tokens"] for r in per_item if r.get("gen_tokens") is not None]
    return {
        "items_with_token_count": len(toks),
        "gen_tokens_total": sum(toks),
        "gen_tokens_mean": (sum(toks) / len(toks)) if toks else None,
        "gen_tokens_max": max(toks) if toks else None,
        "finish_reason": dict(
            collections.Counter(r.get("finish_reason") for r in per_item)
        ),
        "think_end_missing": sum(
            1 for r in per_item if r.get("think_end_found") is False
        ),
        "answer_source": dict(
            collections.Counter(r["answer_source"] for r in per_item)
        ),
        "recover_no_think": not a.no_recover,
        "truncate_at": a.truncate_at,
    }


def write_outputs(out: Path, per_item: list[dict], summary: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    paths.write_jsonl(out / "per_item.jsonl", per_item)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


# ------------------------------------------------------------------------------------------------ BIRD
BIRD_STRATEGIES = ("official_stop", "lenient")


def score_bird(a) -> dict:
    root = paths.data_root(a.data_root)
    db_root = (
        Path(a.db_root) if a.db_root else root / bird_prompt.DEV_DIR / "dev_databases"
    )
    if not a.no_local_copy:
        db_root = localcopy.local_db_root(db_root, "bird_dev_20240627")
    if a.gold_as_pred:
        docs = paths.read_jsonl(
            paths.require(root / bird_prompt.PROMPTS_FILE, "prepare_bird.py")
        )
        samples = [
            {"doc": d, "resps": [[d["gold_sql"]]], "filtered_resps": [d["gold_sql"]]}
            for d in docs
        ]
        files = ["<gold as prediction>"]
    else:
        samples, files = load_samples(a.samples)
    samples.sort(key=lambda s: s["doc"]["idx"])
    idxs = [s["doc"]["idx"] for s in samples]
    if len(set(idxs)) != len(idxs):
        raise SystemExit(
            "duplicate questions in the samples (several runs matched?); pass one run's file"
        )
    if len(idxs) != bird_prompt.N_QUESTIONS and not a.allow_partial:
        raise SystemExit(
            f"{len(idxs)} questions, expected {bird_prompt.N_QUESTIONS} (use --allow_partial)"
        )

    per_item, jobs = [], {s: [] for s in BIRD_STRATEGIES}
    for s in samples:
        d = s["doc"]
        source, ans = pick_answer(s, a)
        rec = {"idx": d["idx"], "question_id": d["question_id"], "db_id": d["db_id"], "difficulty": d["difficulty"],
               "answer_source": source, "answer_chars": len(ans), **gen_info(s)}  # fmt: skip
        db = str(bird_prompt.db_file(db_root, d["db_id"]))
        for name in BIRD_STRATEGIES:
            sql = extract.bird_sql(ans, name)
            rec[f"sql_{name}"], rec[f"write_op_{name}"] = sql, is_write_op(sql)
            jobs[name].append((db, sql, d["gold_sql"]))
        per_item.append(rec)

    summary = {"benchmark": "bird_dev_20240627", "samples": files, "n": len(per_item), "timeout_s": a.timeout,
               "strategies": {}}  # fmt: skip
    for name in BIRD_STRATEGIES:
        res = sqlite_exec.run_pairs(jobs[name], workers=a.workers, timeout=a.timeout)
        by = collections.defaultdict(lambda: [0, 0])
        for rec, r in zip(per_item, res, strict=True):
            rec[f"ex_{name}"], rec[f"status_{name}"] = r.ex, r.status
            by[rec["difficulty"]][0] += r.ex
            by[rec["difficulty"]][1] += 1
        correct = sum(r.ex for r in res)
        summary["strategies"][name] = {
            "correct": correct, "n": len(res), "ex": correct / len(res),
            "by_difficulty": {k: {"correct": c, "n": n, "ex": c / n} for k, (c, n) in sorted(by.items())},
            "empty_sql": sum(1 for rec in per_item if not rec[f"sql_{name}"]),
            "write_op_blocked": sum(1 for r in res if r.status == "blocked"),
            "timeouts": sum(1 for r in res if r.status == "timeout"),
        }  # fmt: skip
        print(
            f"[{name}] EX = {correct}/{len(res)} = {correct / len(res):.6f}", flush=True
        )
    summary["generation"] = generation_summary(per_item, a)
    write_outputs(Path(a.out), per_item, summary)
    return summary


# ---------------------------------------------------------------------------------------------- BEAVER
def _beaver_docs_as_samples(root: Path, config: str) -> list[dict]:
    docs = []
    for split in beaver_prompt.SPLITS:
        docs += paths.read_jsonl(
            paths.require(
                root / "beaver" / "prompts" / config / f"{split}.jsonl",
                "prepare_beaver.py",
            )
        )
    return [
        {
            "doc": d,
            "resps": [[f"<ans>{d['gold_sql']}</ans>"]],
            "filtered_resps": [f"<ans>{d['gold_sql']}</ans>"],
        }
        for d in docs
    ]


def _beaver_metrics(recs: list[dict]) -> dict:
    n = len(recs)
    nonempty = [r for r in recs if not r["gold_empty"]]
    score, score_len = (
        sum(r["score"] for r in recs),
        sum(r["score_lenient"] for r in recs),
    )
    ne, ne_len = (
        sum(r["score"] for r in nonempty),
        sum(r["score_lenient"] for r in nonempty),
    )
    return {
        "n": n, "score": score, "accuracy_including_empty": score / n if n else None,
        "nonempty_gold_total": len(nonempty), "nonempty_gold_score": ne,
        "accuracy_excluding_empty": ne / len(nonempty) if nonempty else None,
        "lenient": {"score": score_len, "accuracy_including_empty": score_len / n if n else None,
                    "nonempty_gold_score": ne_len,
                    "accuracy_excluding_empty": ne_len / len(nonempty) if nonempty else None},
        "gold_errors": sum(r["gold_error"] is not None for r in recs),
        "write_op": sum(r["write_op"] for r in recs),
        "answer_source": dict(collections.Counter(r["answer_source"] for r in recs)),
    }  # fmt: skip


def score_beaver(a) -> dict:
    from importlib.metadata import version

    import pandas as pd

    if version("pandas") != server_exec.BEAVER_PANDAS and not a.allow_other_pandas:
        raise SystemExit(
            f"BEAVER scoring needs pandas {server_exec.BEAVER_PANDAS} (found {version('pandas')}): the official "
            "comparison converts results with DataFrame.astype(str), which differs across pandas versions. "
            "Use --allow_other_pandas to score anyway (not comparable)."
        )
    if a.gold_as_pred:
        if not a.config:
            raise SystemExit("--gold_as_pred needs --config")
        samples, files = (
            _beaver_docs_as_samples(paths.data_root(a.data_root), a.config),
            ["<gold as prediction>"],
        )
    else:
        samples, files = load_samples(a.samples)
    configs = {s["doc"]["config"] for s in samples}
    if len(configs) != 1:
        raise SystemExit(
            f"samples mix BEAVER configurations {sorted(configs)}; score one configuration at a time"
        )
    ids = [s["doc"]["id"] for s in samples]
    if len(set(ids)) != len(ids):
        raise SystemExit(
            "duplicate questions in the samples (several runs matched?); pass one run's file"
        )
    expected = sum(beaver_prompt_counts().values())
    if len(ids) != expected and not a.allow_partial:
        raise SystemExit(
            f"{len(ids)} questions, expected {expected} (use --allow_partial)"
        )

    order = {s: i for i, s in enumerate(beaver_prompt.SPLITS)}
    samples.sort(
        key=lambda s: (order[s["doc"]["split"]], s["doc"]["id"])
    )  # official: per split, sorted by id

    def one(s: dict) -> dict:
        d = s["doc"]
        gold_df, gold_err = server_exec.beaver_query(
            d["gold_sql"].strip(), a.mysql_socket, d["db"]
        )
        gold_df = pd.DataFrame() if gold_df is None else gold_df
        source, ans = pick_answer(s, a)
        pred_sql = extract.beaver_official(ans) if ans else ""
        pred_df, pred_err = (
            server_exec.beaver_query(pred_sql, a.mysql_socket, d["db"])
            if pred_sql
            else (None, None)
        )
        pred_df = pd.DataFrame() if pred_df is None else pred_df
        match, msg = server_exec.beaver_compare(pred_df, gold_df)
        pred_len = extract.beaver_lenient(ans) if ans else ""
        if pred_len == pred_sql:
            match_len, msg_len, err_len = match, msg, pred_err
        else:
            df_len, err_len = (
                server_exec.beaver_query(pred_len, a.mysql_socket, d["db"])
                if pred_len
                else (None, None)
            )
            match_len, msg_len = server_exec.beaver_compare(
                pd.DataFrame() if df_len is None else df_len, gold_df
            )
        return {"id": d["id"], "split": d["split"], "db": d["db"], "category": d.get("category"),
                "in_beaver400": d.get("in_beaver400", False), "score": int(match), "message": msg,
                "gold_empty": bool(gold_df.empty), "pred_empty": bool(pred_df.empty), "gold_error": gold_err,
                "pred_error": pred_err, "answer_source": source, "write_op": is_write_op(pred_sql), "pred_sql": pred_sql,
                "score_lenient": int(match_len), "message_lenient": msg_len, "pred_error_lenient": err_len,
                "pred_sql_lenient": pred_len, **gen_info(s)}  # fmt: skip

    if a.workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(a.workers) as pool:
            per_item = list(pool.map(one, samples))
    else:
        per_item = []
        for k, s in enumerate(samples, 1):
            per_item.append(one(s))
            if k % 500 == 0:
                print(f"  {k}/{len(samples)} scored", flush=True)
    summary = {"benchmark": "beaver", "config": configs.pop(), "samples": files, "query_timeout_s": server_exec.BEAVER_QUERY_TIMEOUT,
               "pandas": version("pandas"), "splits": {}, "workers": a.workers}  # fmt: skip
    for split in beaver_prompt.SPLITS:
        recs = [r for r in per_item if r["split"] == split]
        if recs:
            summary["splits"][split] = _beaver_metrics(recs)
    summary["total"] = _beaver_metrics(per_item)
    summary["beaver400"] = _beaver_metrics([r for r in per_item if r["in_beaver400"]])
    summary["generation"] = generation_summary(per_item, a)
    for name, m in [
        *summary["splits"].items(),
        ("TOTAL", summary["total"]),
        ("beaver400", summary["beaver400"]),
    ]:
        print(f"{name:<9} excl_empty {m['nonempty_gold_score']}/{m['nonempty_gold_total']} = {m['accuracy_excluding_empty']} | "
              f"incl_empty {m['score']}/{m['n']} | gold_errors {m['gold_errors']}", flush=True)  # fmt: skip
    write_outputs(Path(a.out), per_item, summary)
    return summary


def beaver_prompt_counts() -> dict:
    return {"dw": 5787, "dw_real": 121, "nova": 1053, "neutron": 1017}


# ------------------------------------------------------------------------------------------ conversion
def score_conversion(a) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    root = paths.data_root(a.data_root)
    sqlite_root = (
        Path(a.sqlite_root)
        if a.sqlite_root
        else root / "minidev" / "minidev" / "MINIDEV" / "dev_databases"
    )
    if not a.no_local_copy:
        sqlite_root = localcopy.local_db_root(sqlite_root, "minidev")
    if a.gold_as_pred:  # each target dialect's gold against itself
        files, groups = ["<gold as prediction>"], {}
        for t in conversion_prompt.DIALECTS:
            src = next(d for d in conversion_prompt.DIRECTIONS if d.endswith(f"2{t}"))
            docs = paths.read_jsonl(
                paths.require(
                    root / "minidev" / "conversion" / f"{src}.jsonl",
                    "prepare_minidev.py",
                )
            )
            groups[f"{t}2{t}"] = [
                {
                    "doc": {**d, "direction": f"{t}2{t}"},
                    "resps": [[d["gold_sql"]]],
                    "filtered_resps": [d["gold_sql"]],
                }
                for d in docs
            ]
    else:
        samples, files = load_samples(a.samples)
        groups = collections.defaultdict(list)
        for s in samples:
            groups[s["doc"]["direction"]].append(s)
        if len(groups) != len(conversion_prompt.DIRECTIONS) and not a.allow_partial:
            raise SystemExit(
                f"directions {sorted(groups)}; expected all {len(conversion_prompt.DIRECTIONS)} (use --allow_partial)"
            )
    target_of = {"mysql": a.mysql_socket, "postgresql": a.pg_host}
    summary = {
        "benchmark": "sql_conversion",
        "samples": files,
        "timeout_s": a.timeout,
        "directions": {},
    }
    per_item = []
    for direction in sorted(groups):
        ss = sorted(groups[direction], key=lambda s: s["doc"]["question_id"])
        ids = [s["doc"]["question_id"] for s in ss]
        if len(set(ids)) != len(ids):
            raise SystemExit(
                f"{direction}: duplicate questions (several runs matched?)"
            )
        if len(ids) != conversion_prompt.N_QUESTIONS and not a.allow_partial:
            raise SystemExit(
                f"{direction}: {len(ids)} questions, expected {conversion_prompt.N_QUESTIONS}"
            )
        tgt = direction.split("2")[1]
        recs, preds, golds, targets = [], [], [], []
        for s in ss:
            d = s["doc"]
            source, ans = pick_answer(s, a)
            pred = extract.conversion_sql(ans)
            target = (
                str(bird_prompt.db_file(sqlite_root, d["db_id"]))
                if tgt == "sqlite"
                else target_of[tgt]
            )
            if target is None:
                raise SystemExit(
                    f"{direction} needs --{'mysql_socket' if tgt == 'mysql' else 'pg_host'}"
                )
            preds.append(pred)
            golds.append(d["gold_sql"])
            targets.append(target)
            recs.append({"direction": direction, "question_id": d["question_id"], "difficulty": d["difficulty"],
                         "pred_empty": not pred, "answer_source": source, "pred_sql": pred, **gen_info(s)})  # fmt: skip
        if tgt == "sqlite":
            strict = sqlite_exec.run_pairs(
                list(zip(targets, preds, golds, strict=True)),
                workers=a.workers,
                timeout=a.timeout,
            )
        else:
            with ThreadPoolExecutor(a.workers) as pool:
                jobs = zip(targets, preds, golds, strict=True)
                strict = list(
                    pool.map(
                        lambda j, tgt=tgt: server_exec.pair(tgt, *j, timeout=a.timeout),
                        jobs,
                    )
                )

        def tol(i, tgt=tgt, strict=strict, preds=preds, golds=golds, targets=targets):
            return (
                1
                if strict[i].ex
                else server_exec.tolerant(
                    tgt, targets[i], preds[i], golds[i], a.timeout
                )
            )

        with ThreadPoolExecutor(a.workers) as pool:
            tolerant = list(pool.map(tol, range(len(recs))))
        by = collections.defaultdict(lambda: [0, 0])
        for rec, r, t in zip(recs, strict, tolerant, strict=True):
            rec.update({"ex": r.ex, "status": r.status, "ex_tolerant": t})
            by[rec["difficulty"]][0] += r.ex
            by[rec["difficulty"]][1] += 1
        c, ct, n = sum(r.ex for r in strict), sum(tolerant), len(recs)
        summary["directions"][direction] = {
            "correct": c, "n": n, "ex": c / n, "correct_tolerant": ct, "ex_tolerant": ct / n,
            "empty_pred": sum(not p for p in preds),
            "by_difficulty": {k: {"correct": x, "n": m, "ex": x / m} for k, (x, m) in sorted(by.items())},
            "recovered_no_think": sum(r["answer_source"] == "recovered_no_think" for r in recs),
        }  # fmt: skip
        per_item += recs
        print(
            f"{direction:<20} EX {c}/{n} = {c / n:.6f} | tolerant {ct}/{n} = {ct / n:.6f}",
            flush=True,
        )
    tot = [summary["directions"][d] for d in summary["directions"]]
    summary["total"] = {"correct": sum(x["correct"] for x in tot), "correct_tolerant": sum(x["correct_tolerant"] for x in tot),
                        "n": sum(x["n"] for x in tot)}  # fmt: skip
    summary["generation"] = generation_summary(per_item, a)
    write_outputs(Path(a.out), per_item, summary)
    return summary


# ------------------------------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="bench", required=True)

    def common(p):
        p.add_argument(
            "--samples", nargs="+", default=[], help="samples file(s) or quoted glob(s)"
        )
        p.add_argument("--out", required=True)
        p.add_argument(
            "--data_root",
            default=None,
            help=f"default: ${paths.ENV} or {paths.DEFAULT_ROOT}",
        )
        p.add_argument(
            "--truncate_at",
            default=None,
            help="cut each answer at the first occurrence of this text",
        )
        p.add_argument(
            "--no_recover", action="store_true", help="score the harness answer only"
        )
        p.add_argument(
            "--gold_as_pred",
            action="store_true",
            help="score gold SQL against itself (ceiling)",
        )
        p.add_argument(
            "--allow_partial",
            action="store_true",
            help="accept an incomplete set of questions",
        )
        p.add_argument("--workers", type=int, default=16)

    p = sub.add_parser("bird", help="BIRD dev 20240627 (SQLite)")
    common(p)
    p.add_argument(
        "--db_root",
        default=None,
        help="directory with <db_id>/<db_id>.sqlite (default: prepared data)",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="seconds for prediction + gold together",
    )
    p.add_argument(
        "--no_local_copy",
        action="store_true",
        help="execute on the files in place (slow on network filesystems)",
    )

    p = sub.add_parser(
        "beaver",
        help="BEAVER, one oracle configuration per call (MySQL 9.3, pandas 2.2.3)",
    )
    common(p)
    p.set_defaults(workers=1)
    p.add_argument(
        "--mysql_socket",
        default=os.environ.get("SQLB_MYSQL_SOCKET"),
        help="socket of the MySQL 9.3 server with dw, nova, neutron (default: $SQLB_MYSQL_SOCKET)",
    )
    p.add_argument(
        "--config",
        choices=sorted(beaver_prompt.CONFIGS),
        help="configuration for --gold_as_pred",
    )
    p.add_argument("--allow_other_pandas", action="store_true")

    p = sub.add_parser(
        "conversion",
        help="BIRD Mini-Dev dialect conversion (SQLite, MySQL 8.4, PostgreSQL 14)",
    )
    common(p)
    p.add_argument(
        "--mysql_socket",
        default=os.environ.get("SQLB_MYSQL_SOCKET"),
        help="socket of the MySQL 8.4 server with database BIRD (default: $SQLB_MYSQL_SOCKET)",
    )
    p.add_argument(
        "--pg_host",
        default=os.environ.get("SQLB_PG_HOST"),
        help="socket directory of the PostgreSQL 14 server with database bird (default: $SQLB_PG_HOST)",
    )
    p.add_argument(
        "--sqlite_root",
        default=None,
        help="Mini-Dev SQLite databases (default: prepared data)",
    )
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--no_local_copy", action="store_true")

    a = ap.parse_args(argv)
    if a.bench == "beaver" and not a.mysql_socket:
        ap.error(
            "beaver needs --mysql_socket (or run under engines/with_engines.sh beaver-mysql)"
        )
    if not a.samples and not a.gold_as_pred:
        ap.error("--samples is required unless --gold_as_pred")
    {"bird": score_bird, "beaver": score_beaver, "conversion": score_conversion}[
        a.bench
    ](a)
    print("=== DONE ===")


if __name__ == "__main__":
    main()
