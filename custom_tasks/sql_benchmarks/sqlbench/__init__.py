"""Shared code for the execution-based SQL benchmarks (BIRD dev, BEAVER, BIRD Mini-Dev dialect conversion).

Everything here is stdlib-only at import time, so the same files serve the lm-eval tasks
(imported as ``lm_eval.tasks.sql_benchmarks.sqlbench``) and the prepare / rescore scripts, which run
as plain scripts (``python lm_eval/tasks/sql_benchmarks/rescore.py``) and import ``sqlbench`` directly.
Database drivers and pandas are imported lazily by the functions that need them.
"""
