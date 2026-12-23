"""Which text of an lm-eval sample counts as the model's answer (used by the rescoring script).

The vLLM backend passes only the text after the last think-end tag to ``process_results``; with
``log_completion_metadata=True`` an output without that tag becomes an empty answer, even when the
model simply never started thinking. The rescoring script reads the logged ``generation_metadata``
and recovers such outputs: answer empty, no think-end tag, generation stopped normally, reasoning
non-empty and free of any think-start marker. The rule is the one used for all our reference numbers.
"""

from __future__ import annotations

import re


THINK_START = re.compile(
    r"<\|channel>thought|<think>|<ifm\|think>|<think_fast>|<think_faster>"
)


def harness_answer(sample: dict) -> str:
    """The answer string lm-eval scored: ``filtered_resps[0]``, else ``resps[0][0]``."""
    fr = sample.get("filtered_resps")
    if fr:
        return fr[0] if isinstance(fr[0], str) else fr[0][0]
    return sample["resps"][0][0]


def generation_meta(sample: dict) -> dict:
    """The first completion's ``generation_metadata`` dict (empty if it was not logged)."""
    gm = sample.get("generation_metadata") or [[{}]]
    meta = gm[0][0] if isinstance(gm[0], list) else gm[0]
    return meta or {}


def select_answer(sample: dict, recover: bool = True) -> tuple[str, str]:
    """Return ``(source, text)`` with source ``answer``, ``recovered_no_think`` or ``empty``."""
    ans = harness_answer(sample)
    if ans.strip() or not recover:
        return ("answer" if ans.strip() else "empty"), ans
    meta = generation_meta(sample)
    reasoning = meta.get("reasoning") or ""
    if (
        meta.get("has_think_end_token") is False
        and meta.get("finish_reason") == "stop"
        and reasoning.strip()
        and not THINK_START.search(reasoning)
    ):
        return "recovered_no_think", reasoning
    return "empty", ans


def truncate(text: str, truncate_at: str | None) -> str:
    """Cut ``text`` at the first ``truncate_at`` (an end-of-turn token a checkpoint failed to register)."""
    return text.split(truncate_at, 1)[0] if truncate_at else text
