"""BIRD dev prompt, identical to the official bird-bench/mini_dev ``generate_combined_prompts_one``
(commit abd11b6d) for SQLite with evidence: schema DDL, question and evidence, chain-of-thought line,
instruction. Re-implemented here; the strings are reproduced byte for byte.
"""

from __future__ import annotations

from pathlib import Path

from .sqlite_exec import connect_readonly


VERSION = "20240627"
DEV_DIR = Path("bird") / f"dev_{VERSION}"  # relative to the data root
PROMPTS_FILE = Path("bird") / f"prompts_dev_{VERSION}.jsonl"
N_QUESTIONS = 1534
DIALECT = "SQLite"


def db_file(db_root: Path, db_id: str) -> Path:
    return db_root / db_id / f"{db_id}.sqlite"


def schema_prompt(db_path: str | Path) -> str:
    """CREATE statements of all tables in ``sqlite_master`` order, joined by a blank line.

    The official code compares each result row (a tuple) with the string "sqlite_sequence", so that
    table is never skipped; this reproduces it.
    """
    conn = connect_readonly(db_path)
    try:
        names = [
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        ddl = [
            conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)
            ).fetchone()[0]
            for name in names
        ]
    finally:
        conn.close()
    return "\n\n".join(ddl)


def comment_prompt(question: str, knowledge: str | None) -> str:
    knowledge_text = " and understanding External Knowledge" if knowledge else ""
    knowledge_prompt = f"-- External Knowledge: {knowledge}" if knowledge else ""
    return (
        f"-- Using valid {DIALECT}{knowledge_text}, answer the following questions for the tables provided above.\n"
        f"-- {question}\n"
        f"{knowledge_prompt}"
    )


COT_PROMPT = (
    f"\nGenerate the {DIALECT} for the above question after thinking step by step: "
)
INSTRUCTION_PROMPT = (
    "\n        \nIn your response, you do not need to mention your intermediate steps. \n"
    "        Do not include any comments in your response.\n"
    "        Do not need to start with the symbol ```\n"
    f"        You only need to return the result {DIALECT} SQL code\n"
    "        start from SELECT\n"
    "        "
)


def combined_prompt(schema: str, question: str, evidence: str | None) -> str:
    return "\n\n".join(
        [schema, comment_prompt(question, evidence), COT_PROMPT, INSTRUCTION_PROMPT]
    )
