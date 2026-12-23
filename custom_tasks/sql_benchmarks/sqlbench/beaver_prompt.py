"""BEAVER prompts for the oracle configurations, identical to the official beaverbench/beaver
``eval/fewshot/prompt.py::get_ete_prompts`` (commit 5a6509f6) with ``gold_tables=True``:

  goldtables : gold tables only                                  (official ``--gold_tables``)
  setting1   : gold tables + column mapping + join keys          (official ``run.sh --setting 1``)
  setting2   : setting1 + domain knowledge + query decomposition (official ``run.sh --setting 2``)

Each prompt is [system (per question), user (one-shot example of the split), assistant
("SQL: <ans>...</ans>"), user (question)]. Re-implemented here with the official strings; the example
tables are rendered with ``pandas.DataFrame.to_markdown`` exactly as upstream does, so prompts are
byte-identical only with the pandas/tabulate versions the reference prompts were built with
(``RENDER_VERSIONS``; the prepare script checks them). pandas is imported lazily.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass


SPLITS = ("dw", "dw_real", "nova", "neutron")
TABLE_SOURCE = {"dw": "dw", "dw_real": "dw", "nova": "nova", "neutron": "neutron"}
RENDER_VERSIONS = {"pandas": "3.0.3", "tabulate": "0.10.0"}
BEAVER400_SEED, BEAVER400_PER_SPLIT = 77, 100
DB_TYPE = "MySQL"


@dataclass(frozen=True)
class Flags:
    join_keys: bool
    mapping: bool
    knowledge: bool
    decomp: bool


CONFIGS = {
    "goldtables": Flags(join_keys=False, mapping=False, knowledge=False, decomp=False),
    "setting1": Flags(join_keys=True, mapping=True, knowledge=False, decomp=False),
    "setting2": Flags(join_keys=True, mapping=True, knowledge=True, decomp=True),
}


# ------------------------------------------------------------------ HF rows -> official JSON layout
def parse_if_string(val, default_type=list):
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:  # noqa: BLE001  (official download_hf.py behaviour)
            return default_type()
    return val if val is not None else default_type()


def convert_queries(rows) -> list[dict]:
    """Same mapping as the official ``data/download_hf.py``."""
    return [
        {
            "id": r.get("id"),
            "question": r.get("question"),
            "db": r.get("db"),
            "sql": r.get("sql"),
            "tables": parse_if_string(r.get("tables")),
            "column_mapping": parse_if_string(r.get("column_mapping"), dict),
            "join_keys": parse_if_string(r.get("join_keys")),
            "domain_knowledge": parse_if_string(r.get("domain_knowledge")),
            "sub_questions": parse_if_string(r.get("sub_questions")),
            "sub_sqls": parse_if_string(r.get("sub_sqls")),
            "category": r.get("category"),
            "detailed_category": r.get("detailed_category"),
            "contains_domain_knowledge": r.get("contains_domain_knowledge"),
        }
        for r in rows
    ]


def convert_tables(rows) -> dict[str, dict]:
    out = {}
    for r in rows:
        out[r.get("table_name")] = {
            "db": r.get("db"),
            "table_name": r.get("table_name"),
            "column_names": parse_if_string(r.get("column_names")),
            "column_types": parse_if_string(r.get("column_types")),
            "example_rows": parse_if_string(r.get("example_rows")),
            "example_columns": parse_if_string(r.get("example_columns")),
        }
    return out


def beaver400_ids(queries: list[dict]) -> list[str]:
    """Ids of the 100-question per-split sample used for our BEAVER-400 numbers (official sampling)."""
    return [
        q["id"]
        for q in random.Random(BEAVER400_SEED).sample(
            queries, min(BEAVER400_PER_SPLIT, len(queries))
        )
    ]


# --------------------------------------------------------------------------------- prompt pieces
def format_table(name: str, corpus: dict) -> str:
    import pandas as pd

    t = corpus[name]
    md = pd.DataFrame(t["example_rows"], columns=t["column_names"]).to_markdown(
        index=False
    )
    return "\n".join([f"Table name: {name}", f"Example table content:\n{md}"])


def format_tables(names: list[str], corpus: dict) -> str:
    return "\n\n".join(format_table(t, corpus) for t in names)


def _mapping(mapping: dict) -> str:
    desc = []
    for phrase, cols in mapping.items():
        parts = []
        for col in cols:
            table, column = col.split(".")
            parts.append(f"column {column} in table {table.lower()}")
        desc.append(f'"{phrase}" in the user question refers to {", ".join(parts)}')
    return "\n".join(desc)


def _join_keys(join_keys: list) -> str:
    return "\n".join(
        f"{l.split('.')[0]} joins {r.split('.')[0]} on {l} = {r}" for l, r in join_keys
    )


def _knowledge(items: list) -> str:
    return "\n".join(items)


def _decomp(subquestions: list) -> str:
    return "\n".join(f"Subquery {i + 1}: {q}" for i, q in enumerate(subquestions))


def user_message(q: dict, tables: list[str], corpus: dict, f: Flags) -> str:
    desc = [format_tables(tables, corpus), f"User question: {q['question']}"]
    if f.mapping:
        desc.append(f"Mapping:\n{_mapping(q['column_mapping'])}")
    if f.join_keys:
        desc.append(f"Join keys:\n{_join_keys(q['join_keys'])}")
    if f.knowledge and _knowledge(q["domain_knowledge"]) != "":
        desc.append(f"Domain knowledge:\n{_knowledge(q['domain_knowledge'])}")
    if f.decomp and _decomp(q["sub_questions"]) != "":
        desc.append(f"Query decomposition:\n{_decomp(q['sub_questions'])}")
    return "\n\n".join(desc)


def system_message(q: dict, f: Flags, structures: dict) -> str:
    has_knowledge = f.knowledge and _knowledge(q["domain_knowledge"]) != ""
    has_decomp = f.decomp and _decomp(q["sub_questions"]) != ""
    parts = ["You are given a list of tables", "a user question"]
    if f.join_keys:
        parts.append("join keys among the provided tables")
    if f.mapping:
        parts.append(
            "a mapping from information mentioned in the user question to columns in the provided tables"
        )
    if has_knowledge:
        parts.append("domain knowledge")
    if has_decomp:
        parts.append("decomposition of the user question")
    parts[-1] = f"and {parts[-1]}"
    s = ", ".join(parts) + ", "
    s += (
        f"your task is output a {DB_TYPE} SQL statement that can be used to answer the user question based on the "
        f"provided information. You need to ensure that syntax and functions used in your SQL statement are "
        f"appropriate for {DB_TYPE} database. If you are unable to determine the SQL statement, output None. "
    )
    if f.mapping:
        s += "You should use the provided mapping to determine which columns and tables should be used in the SQL statement. "
    if f.join_keys:
        s += "You should use the provided join keys to determine how to connect the tables in the SQL statement. "
    if has_knowledge:
        s += "You should use the provided domain knowledge to determine which tables, columns, and literals should be used in the SQL statement. "
    if has_decomp:
        s += (
            "You must answer each subquery individually and then combine them to form the complete SQL statement. "
            "Each subquery you generate must be explicitly used in the final SQL statement, without being simplified. "
        )
        s += (
            "Below is the structure of the SQL statement with subqueries denoted. "
            "Each provided subquery is used in the final SQL statement in such a structure."
        )
        name = q.get("detailed_category")
        if name and name != "real" and name in structures:
            s += f"\n\n{structures[name]['structure']}"
            s += f"\n\n{structures[name]['subquery_decomposition']} "
    s += "The SQL statement need to be wrapped in <ans></ans> tags."
    return s


def oneshot(example: dict, corpus: dict, f: Flags) -> dict:
    return {
        "user": user_message(example, example["tables"], corpus, f),
        "assistant": f"SQL: <ans>{example['sql']}</ans>",
    }


def build_split(
    config: str,
    split: str,
    queries: list[dict],
    corpus: dict,
    example: dict,
    structures: dict,
):
    """Docs (one per question, file order) and the one-shot turn pair for one config and split."""
    f = CONFIGS[config]
    sample = set(beaver400_ids(queries))
    docs = [
        {
            "id": q["id"],
            "split": split,
            "db": q["db"],
            "config": config,
            "question": q["question"],
            "gold_sql": q["sql"],
            "category": q.get("category"),
            "detailed_category": q.get("detailed_category"),
            "in_beaver400": q["id"] in sample,
            "system": system_message(q, f, structures),
            "user": user_message(q, q["tables"], corpus, f),
        }
        for q in queries
    ]
    return docs, oneshot(example, corpus, f)


def messages(doc: dict, shot: dict) -> list[dict]:
    return [
        {"role": "system", "content": doc["system"]},
        {"role": "user", "content": shot["user"]},
        {"role": "assistant", "content": shot["assistant"]},
        {"role": "user", "content": doc["user"]},
    ]
