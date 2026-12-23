"""Write/DDL detection. Such SQL is never executed (it would modify the database for later items)."""

from __future__ import annotations

import re


_LEAD = re.compile(r"^[\s(]*([A-Za-z]+)")
WRITE_VERBS = {
    "INSERT", "UPDATE", "DELETE", "REPLACE", "DROP", "CREATE", "ALTER", "TRUNCATE", "RENAME",
    "GRANT", "REVOKE", "ATTACH", "DETACH", "PRAGMA", "VACUUM", "REINDEX", "LOAD", "CALL", "LOCK", "SET",
}  # fmt: skip
_CTE_DML = re.compile(r"\)\s*(INSERT|UPDATE|DELETE|REPLACE)\b", re.IGNORECASE)


def is_write_op(sql: str) -> bool:
    """True if the statement verb writes: a write verb first, or a DML verb inside a WITH statement.

    Functions such as ``REPLACE(str, a, b)`` inside a SELECT are not flagged.
    """
    m = _LEAD.match(sql or "")
    if not m:
        return False
    verb = m.group(1).upper()
    if verb in WRITE_VERBS:
        return True
    return verb == "WITH" and bool(_CTE_DML.search(sql))
