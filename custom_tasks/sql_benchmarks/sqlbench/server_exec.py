"""Execution on MySQL / PostgreSQL servers (used by the rescoring script only).

BEAVER follows the official beaverbench/beaver ``eval/utils/ex_acc.py``: each query runs on its own
connection in a thread and is abandoned after 10 s; results become pandas DataFrames and are compared
as sets of rows after ``astype(str)`` and stripping. That string conversion is pandas-version
dependent, so ``rescore.py beaver`` requires pandas 2.2.3, the version of our reference scores.

Mini-Dev conversion follows bird-bench/mini_dev ``evaluation_ex.execute_model``: prediction then gold
on one connection under one 30 s window, set equality of the rows (strict EX), plus our tolerant
diagnostic that rounds numbers to 4 decimals and strips strings.
Drivers (``mysql-connector-python``, ``pymysql``, ``psycopg2``) and pandas are imported lazily.
"""

from __future__ import annotations

import contextlib
import decimal
import threading
import time

from .sqlite_exec import PairResult


BEAVER_QUERY_TIMEOUT = 10.0
BEAVER_PANDAS = "2.2.3"


# ------------------------------------------------------------------------------------------- BEAVER
def beaver_query(
    sql: str, socket: str, database: str, timeout: float = BEAVER_QUERY_TIMEOUT
):
    """Run ``sql`` on MySQL; return ``(DataFrame, None)`` or ``(None, error)`` like the official helper."""
    import mysql.connector
    import pandas as pd

    holder = {"df": None, "error": None, "completed": False}

    def work():
        conn = cur = None
        try:
            conn = mysql.connector.connect(unix_socket=socket, user="root", password="", database=database,
                                           connection_timeout=int(timeout))  # fmt: skip
            cur = conn.cursor()
            cur.execute(sql)
            if cur.description is None:
                rows, cols = [], []
            else:
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
            holder["df"] = pd.DataFrame(rows, columns=cols)
            holder["completed"] = True
        except mysql.connector.Error as err:
            holder["error"] = f"Database Error: {err}"
        except Exception as e:  # noqa: BLE001  (official ex_acc.py behaviour)
            holder["error"] = f"Error: {e}"
        finally:
            for obj in (cur, conn):
                if obj is not None:
                    with contextlib.suppress(Exception):
                        obj.close()

    t = threading.Thread(target=work, daemon=True)
    t.start()
    start = time.time()
    while t.is_alive():
        t.join(timeout=0.5)
        if time.time() - start > timeout:
            return None, "Timeout exceeded"
    return (holder["df"], None) if holder["completed"] else (None, holder["error"])


def _normalize(df) -> list[list]:
    if df is None or df.empty:
        return []
    df = df.astype(str)
    try:
        df = df.map(lambda x: x.strip() if isinstance(x, str) else x)
    except AttributeError:  # pandas < 2.1
        df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)
    return df.values.tolist()


def beaver_compare(pred_df, gold_df) -> tuple[bool, str]:
    """Official comparison: set of normalized rows, column names ignored, two empty results match."""
    pred_empty = pred_df is None or pred_df.empty
    gold_empty = gold_df is None or gold_df.empty
    if pred_empty and gold_empty:
        return True, "Both empty"
    if pred_empty or gold_empty:
        return False, "One is empty, other is not"
    pred_rows, gold_rows = _normalize(pred_df), _normalize(gold_df)
    n_pred = len(pred_rows[0]) if pred_rows else 0
    n_gold = len(gold_rows[0]) if gold_rows else 0
    if n_pred != n_gold:
        return False, f"Column count mismatch: pred {n_pred} vs gold {n_gold}"
    if {tuple(r) for r in pred_rows} == {tuple(r) for r in gold_rows}:
        return True, "Match (values match, ignoring column names)"
    return False, "Values mismatch"


# ------------------------------------------------------------------------------------------ Mini-Dev
def connect(dialect: str, target: str):
    """``target``: MySQL socket path, PostgreSQL socket directory, or SQLite file path."""
    if dialect == "mysql":
        import pymysql

        return pymysql.connect(
            unix_socket=target, user="root", password="", database="BIRD"
        )
    if dialect == "postgresql":
        import psycopg2

        return psycopg2.connect(host=target, dbname="bird", user="postgres")
    if dialect == "sqlite":
        from .sqlite_exec import connect_readonly

        return connect_readonly(target)
    raise ValueError(dialect)


def _in_thread(fn, timeout: float):
    out = {}

    def work():
        try:
            out["value"] = fn()
        except Exception as e:  # noqa: BLE001  (any failure scores 0, as officially)
            out["error"] = f"{type(e).__name__}: {str(e)[:200]}"

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        return None, "timeout"
    return out.get("value"), out.get("error")


def pair(
    dialect: str, target: str, pred_sql: str, gold_sql: str, timeout: float = 30.0
) -> PairResult:
    """Strict EX: prediction then gold on one connection, one window, set equality."""

    def run():
        conn = connect(dialect, target)
        try:
            cur = conn.cursor()
            cur.execute(pred_sql)
            pred = cur.fetchall()
            cur.execute(gold_sql)
            gold = cur.fetchall()
            return int(set(pred) == set(gold))
        finally:
            conn.close()

    value, err = _in_thread(run, timeout)
    if err == "timeout":
        return PairResult(0, "timeout")
    if err:
        return PairResult(0, "error", err)
    return PairResult(value, "ok")


def query(dialect: str, target: str, sql: str, timeout: float = 30.0):
    def run():
        conn = connect(dialect, target)
        try:
            cur = conn.cursor()
            cur.execute(sql)
            return cur.fetchall()
        finally:
            conn.close()

    return _in_thread(run, timeout)


def _norm_row(row) -> tuple:
    return tuple(
        round(float(v), 4)
        if isinstance(v, (decimal.Decimal, float))
        else (v.strip() if isinstance(v, str) else v)
        for v in row
    )


def tolerant(
    dialect: str, target: str, pred_sql: str, gold_sql: str, timeout: float = 30.0
) -> int:
    """Diagnostic EX: equal row sets after rounding numbers to 4 decimals and stripping strings."""
    if not pred_sql:
        return 0
    pred, err = query(dialect, target, pred_sql, timeout)
    if err:
        return 0
    gold, err = query(dialect, target, gold_sql, timeout)
    if err:
        return 0
    return int({_norm_row(r) for r in pred} == {_norm_row(r) for r in gold})
