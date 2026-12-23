"""BIRD Mini-Dev dialect conversion (our task on the official parallel gold SQL).

For every direction src->tgt over {sqlite, mysql, postgresql} and each of the 500 Mini-Dev questions,
the prompt gives the source-dialect gold SQL and the target database's DDL (from the target engine's
own dump, or ``sqlite_master`` for SQLite) and asks for the target-dialect query; the reference is the
target-dialect gold SQL. 6 directions x 500 = 3000 prompts.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from .sqlite_exec import connect_readonly


if TYPE_CHECKING:
    from pathlib import Path


DIALECTS = {"sqlite": "SQLite", "mysql": "MySQL", "postgresql": "PostgreSQL"}
HF_FILES = {
    "sqlite": "mini_dev_sqlite",
    "mysql": "mini_dev_mysql",
    "postgresql": "mini_dev_pg",
}
DIRECTIONS = [f"{s}2{t}" for s in DIALECTS for t in DIALECTS if s != t]
N_QUESTIONS = 500
TEMPLATE = (
    "Convert the following {S} query into an equivalent {T} query for the database below. "
    "The {T} query must return exactly the same result as the original query. "
    "Output only the converted {T} query in a ```sql code block.\n\n"
    "Database schema ({T}):\n{SCHEMA}\n\n{S} query:\n```sql\n{SQL}\n```"
)
_MYSQL_TABLE = re.compile(r"CREATE TABLE `([^`]+)` \((.*?)\n\) ENGINE[^;]*;", re.DOTALL)
_PG_TABLE = re.compile(
    r'CREATE TABLE public\.("?)([A-Za-z0-9_]+)\1 \((.*?)\n\);', re.DOTALL
)


def load_gold(path: Path) -> dict[int, dict]:
    text = path.read_text()
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return {r["question_id"]: r for r in rows}


def flat(sql: str) -> str:
    return " ".join(sql.split())


def schemas(minidev: Path) -> dict[str, dict[str, str]]:
    """DDL per dialect per database, tables in SQLite ``sqlite_master`` order."""
    db_tables, ddl = {}, {d: {} for d in DIALECTS}
    for dbdir in sorted((minidev / "MINIDEV" / "dev_databases").iterdir()):
        if not dbdir.is_dir():
            continue
        conn = connect_readonly(dbdir / f"{dbdir.name}.sqlite")
        try:
            rows = [
                (n, s)
                for n, s in conn.execute(
                    "SELECT name, sql FROM sqlite_master WHERE type='table'"
                )
                if n != "sqlite_sequence"
            ]
        finally:
            conn.close()
        db_tables[dbdir.name] = [n for n, _ in rows]
        for n, s in rows:
            ddl["sqlite"][n.lower()] = s
    text = (minidev / "MINIDEV_mysql" / "BIRD_dev.sql").read_text(errors="replace")
    for m in _MYSQL_TABLE.finditer(text):
        ddl["mysql"][m.group(1).lower()] = m.group(0)
    text = (minidev / "MINIDEV_postgresql" / "BIRD_dev.sql").read_text(errors="replace")
    for m in _PG_TABLE.finditer(text):
        ddl["postgresql"][m.group(2).lower()] = m.group(0).replace(
            "CREATE TABLE public.", "CREATE TABLE ", 1
        )
    del text
    missing = {
        d: [t for ts in db_tables.values() for t in ts if t.lower() not in ddl[d]]
        for d in ddl
    }
    if any(missing.values()):
        raise ValueError(f"DDL not found for tables: {missing}")
    return {
        d: {
            db: "\n\n".join(ddl[d][t.lower()] for t in ts)
            for db, ts in db_tables.items()
        }
        for d in ddl
    }


def build_docs(
    gold: dict[str, dict[int, dict]], schema: dict[str, dict[str, str]]
) -> dict[str, list[dict]]:
    qids = sorted(gold["sqlite"])
    if len(qids) != N_QUESTIONS or any(sorted(gold[d]) != qids for d in DIALECTS):
        raise ValueError("Mini-Dev gold files do not cover the same 500 question ids")
    docs = {}
    for direction in DIRECTIONS:
        s, t = direction.split("2")
        rows = []
        for q in qids:
            src, tgt = gold[s][q], gold[t][q]
            prompt = TEMPLATE.format(
                S=DIALECTS[s],
                T=DIALECTS[t],
                SCHEMA=schema[t][src["db_id"]],
                SQL=src["SQL"].strip(),
            )
            rows.append(
                {
                    "id": f"{direction}::{q}",
                    "direction": direction,
                    "question_id": q,
                    "db_id": tgt["db_id"],
                    "difficulty": tgt["difficulty"],
                    "gold_sql": flat(tgt["SQL"]),
                    "prompt": prompt,
                }
            )
        docs[direction] = rows
    return docs
