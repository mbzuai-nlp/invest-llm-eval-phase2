r"""SQL extraction from model answers, one rule per benchmark.

BIRD's official client generates with stop strings ``["--", "\n\n", ";", "#"]`` and uses the raw text.
That cannot be applied during generation to a thinking model, so both BIRD rules run on the answer
after the reasoning: ``official_stop`` (cut at the first official stop string) and ``lenient`` (the
headline: last ```sql block if any, from the first SELECT/WITH, cut at the first ';').
BEAVER uses its official ``<ans>...</ans>`` rule. Conversion takes the last fenced block.
"""

from __future__ import annotations

import re


BIRD_OFFICIAL_STOPS = ["--", "\n\n", ";", "#"]
_BIRD_FENCE = re.compile(
    r"```[ \t]*(?:sql|sqlite)?[ \t]*\n?(.*?)```", re.DOTALL | re.IGNORECASE
)
_START = re.compile(r"\b(SELECT|WITH)\b", re.IGNORECASE)
_BEAVER_FENCE = re.compile(
    r"```[ \t]*(?:sql|sqlite|mysql)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE
)
_ANY_FENCE = re.compile(r"```[ \t]*[A-Za-z0-9_+-]*[ \t]*\n(.*?)```", re.DOTALL)


def bird_official_stop(answer: str) -> str:
    s = answer or ""
    cut = min(
        (i for i in (s.find(t) for t in BIRD_OFFICIAL_STOPS) if i >= 0), default=len(s)
    )
    return s[:cut].strip()


def bird_lenient(answer: str) -> str:
    s = answer or ""
    blocks = _BIRD_FENCE.findall(s)
    if blocks:
        s = blocks[-1]
    m = _START.search(s)
    if not m:
        return ""
    return s[m.start() :].split(";", 1)[0].strip()


def bird_sql(answer: str, strategy: str) -> str:
    """SQL as executed by the BIRD scorer (``lenient`` also turns tabs into spaces)."""
    if strategy == "lenient":
        return bird_lenient(answer).replace("\t", " ")
    if strategy == "official_stop":
        return bird_official_stop(answer)
    raise ValueError(f"unknown BIRD extraction strategy {strategy!r}")


def beaver_official(answer: str) -> str:
    """BEAVER's rule: text inside the last ``<ans>``/first ``</ans>``, then inside a ```sql fence."""
    s = answer or ""
    if "<ans>" in s:
        s = s.split("<ans>")[-1]
    if "</ans>" in s:
        s = s.split("</ans>")[0]
    if "```sql" in s:
        s = s.split("```sql")[-1]
    if "```" in s:
        s = s.split("```")[0]
    return s.strip()


def beaver_lenient(answer: str) -> str:
    """Diagnostic: the official rule when ``<ans>`` is present, else last sql fence or first SELECT/WITH."""
    s = answer or ""
    if "<ans>" in s:
        return beaver_official(s)
    blocks = _BEAVER_FENCE.findall(s)
    s = blocks[-1] if blocks else s
    m = _START.search(s)
    return s[m.start() :].strip() if m else ""


def conversion_sql(answer: str) -> str:
    """Last fenced block (any language tag), else the text from the first SELECT/WITH; cut at ';'."""
    blocks = _ANY_FENCE.findall(answer or "")
    s = blocks[-1] if blocks else (answer or "")
    m = _START.search(s)
    if not m:
        return ""
    return " ".join(s[m.start() :].split(";", 1)[0].split())
