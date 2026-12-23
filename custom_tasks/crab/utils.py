"""CRAB, official setup (lm-evaluation-harness, generative).

CRAB: Romanou et al., "CRAB: Assessing the Strength of Causal Relationships
Between Real-world Events", EMNLP 2023. https://arxiv.org/abs/2311.04284
Official code: https://github.com/agromanou/CRAB (src/prompts.json,
src/pairwise_causality.py, src/graded_causality.py).

Parity with the official code:
  * Prompts are read from the official src/prompts.json at import time (a copy
    of the author repo, verified byte-identical), so the wording is exact,
    including its typos ("Event A and Event B" in the score prompt).
  * `instructions` is the system message and `question` the user message, as in
    the official GPT-4 call (the paper's headline model).
  * Decoding: temperature 0.2, max 256 tokens, no stop sequences (GPT-4 call).
  * Articles are inserted raw (no strip), as `str.format` does in the official
    scripts. The released data keeps literal "\\n" sequences inside articles;
    they reach the model unchanged, as they did for the authors.
  * Zero-shot (`"shot": ""` in prompts.json).

Not in the official code (it ships no scoring script), so taken from the paper:
  * Metric: macro-F1 for every task (paper Table 2).
  * Binary gold: causal ("yes") when the human score is >= 50 (paper's Table 2
    threshold; same as classes A/B).
  * Score task: the model's 0-100 score is mapped to the 4 classes
    >=80 A, >=50 B, >=20 C, else D (paper Sec. 3.5 / 5.2).
  * In-doc / cross-doc split: pairwise = both events from the same article;
    MCQ = effect and correct cause from the same article (author README).

Answer parsing (`strict`, used for the headline metrics) follows what the
official prompts ask for: the last <Answer>...</Answer> tag for the multiclass,
score and MCQ prompts, and a single yes/no word for the binary prompt. A
response that does not follow the format counts as wrong (it adds a false
negative for its gold class). `lenient_*` metrics are a diagnostic that also
accepts \\boxed{...}, "Answer: X", or a bare answer.
"""

import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

DATA_ROOT = Path("/lustre/scratch/shared-folders/investllm-project/data/benchmarks/crab")
PROMPTS_PATH = DATA_ROOT / "src" / "prompts.json"

GRADES = ["A", "B", "C", "D"]
YES_NO = ["yes", "no"]


@lru_cache(maxsize=None)
def _prompt(name):
    with open(PROMPTS_PATH) as f:
        for p in json.load(f):
            if p["prompt_name"] == name:
                return p["prompt_template"]
    raise KeyError(name)


SUITE_PROMPT = {
    "binary": "pairwise_binary_w_context",
    "multiclass": "pairwise_bins_4_w_context",
    "score": "pairwise_score_w_context",
    "mcq": "mcq_w_context",
}

SYSTEM_PROMPT = _prompt("pairwise_binary_w_context")["instructions"]
assert all(_prompt(n)["instructions"] == SYSTEM_PROMPT for n in SUITE_PROMPT.values())


# ---------------------------------------------------------------------------
# Docs
# ---------------------------------------------------------------------------

def _score_to_class(score):
    if score >= 80:
        return "A"
    if score >= 50:
        return "B"
    if score >= 20:
        return "C"
    return "D"


def _pairwise(dataset, suite):
    def add(doc, idx):
        cls = doc["class"].strip().upper()
        assert cls == _score_to_class(doc["score"]), (idx, doc["score"], cls)
        gold = {"binary": "yes" if doc["score"] >= 50 else "no"}.get(suite, cls)
        return {"suite": suite, "row": idx, "gold": gold, "system_prompt": SYSTEM_PROMPT,
                "in_doc": doc["article_id_a"] == doc["article_id_b"]}
    return dataset.map(add, with_indices=True)


def process_docs_binary(dataset):
    return _pairwise(dataset, "binary")


def process_docs_multiclass(dataset):
    return _pairwise(dataset, "multiclass")


def process_docs_score(dataset):
    return _pairwise(dataset, "score")


def process_docs_mcq(dataset):
    def add(doc, idx):
        g = doc["correct"].strip().upper()
        l = g.lower()
        # Short hash of the full item, used only to find duplicate rows.
        key = json.dumps([doc["effect"], [doc["choice_" + c] for c in "abcd"], g], sort_keys=True)
        return {"suite": "mcq", "row": idx, "gold": g, "system_prompt": SYSTEM_PROMPT,
                "in_doc": doc["effect"]["article_effect"] == doc["choice_" + l]["article_" + l],
                "uid": hashlib.sha1(key.encode()).hexdigest()[:16]}
    return dataset.map(add, with_indices=True)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def _question(doc):
    q = _prompt(SUITE_PROMPT[doc["suite"]])["question"]
    if doc["suite"] == "mcq":
        e = doc["effect"]
        # Articles follow option order. The official script orders them by an
        # internal cause index that the released data does not keep.
        return q.format(e["article_effect"],
                        *[doc["choice_" + c]["article_" + c] for c in "abcd"],
                        e["effect"],
                        *[doc["choice_" + c]["event_" + c] for c in "abcd"])
    return q.format(doc["article_a"], doc["article_b"], doc["event_a"], doc["event_b"])


def doc_to_text(doc):
    """User turn only; the system prompt goes through `description` (system role)."""
    return _question(doc)


def doc_to_target(doc):
    return doc["gold"]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

_TAG = re.compile(r"<\s*answer\s*>(.*?)<\s*/\s*answer\s*>", re.I | re.S)
_LETTER = re.compile(r"[\s\*\[\(\"'`]*([A-D])(?![A-Za-z0-9/])", re.I)
_NUMBER = re.compile(r"[\s\*\"'`]*(?:score\s*[:=]?\s*)?(\d+(?:\.\d+)?)(?:\s*/\s*100\b)?(?!\s*/\s*\d)(?![\d.])", re.I)
_YESNO = re.compile(r"[\s\*\"'`]*(?:(?:final\s+)?answer\s*[:\-]?\s*)?[\*\"'`]*(yes|no)\b", re.I)
_BOXED = re.compile(r"\\boxed\{\s*(?:\\text(?:bf)?\{)?\s*([^{}]*?)\s*\}")
_ANSWER_IS = re.compile(r"(?:final\s+answer|answer|score)\s*(?:is)?\s*[:\-]?\s*(.{1,40})", re.I)


def answer_text(response):
    """The model's answer. Reasoning (<think> blocks) is already removed by the
    harness before process_results, so nothing is stripped here."""
    return (response or "").strip()


def _pick(suite, s):
    """Read one answer of the suite's type from the start of string s."""
    if s is None:
        return None
    if suite == "binary":
        m = _YESNO.match(s)
        return m.group(1).lower() if m else None
    if suite == "score":
        m = _NUMBER.match(s)
        if m and 0 <= float(m.group(1)) <= 100:
            return float(m.group(1))
        return None
    m = _LETTER.match(s)
    return m.group(1).upper() if m else None


def parse_strict(response, suite):
    text = answer_text(response)
    if text is None:
        return None
    tags = _TAG.findall(text)
    if tags:
        return _pick(suite, tags[-1].strip())
    if suite == "binary":
        # Prompt: "Please answer in a single word: yes or no."
        return _pick(suite, text)
    return None


def parse_lenient(response, suite):
    strict = parse_strict(response, suite)
    if strict is not None:
        return strict
    text = answer_text(response)
    if not text:
        return None
    for cand in reversed(_BOXED.findall(text)):
        v = _pick(suite, cand)
        if v is not None:
            return v
    for cand in reversed(_ANSWER_IS.findall(text)):
        v = _pick(suite, cand)
        if v is not None:
            return v
    v = _pick(suite, text)
    if v is not None and (suite == "score" or len(text) <= 40):
        return v
    return None


def _to_class(suite, value):
    if value is None:
        return None
    return _score_to_class(value) if suite == "score" else value


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

METRICS = {
    "binary": ["macro_f1", "accuracy", "coverage", "f1_yes", "f1_no",
               "macro_f1_in_doc", "macro_f1_cross_doc", "lenient_macro_f1", "lenient_coverage"],
    "multiclass": ["macro_f1", "accuracy", "coverage", "f1_A", "f1_B", "f1_C", "f1_D",
                   "macro_f1_in_doc", "macro_f1_cross_doc", "lenient_macro_f1", "lenient_coverage"],
    "score": ["macro_f1", "accuracy", "coverage", "f1_A", "f1_B", "f1_C", "f1_D",
              "macro_f1_in_doc", "macro_f1_cross_doc", "lenient_macro_f1", "lenient_coverage",
              "score_mae", "score_pearson"],
    "mcq": ["macro_f1", "accuracy", "coverage", "macro_f1_in_doc", "macro_f1_cross_doc",
            "macro_f1_unique", "accuracy_unique", "lenient_macro_f1", "lenient_coverage"],
}


def process_results(doc, results):
    response = results[0] if results else ""
    suite = doc["suite"]
    strict = parse_strict(response, suite)
    lenient = parse_lenient(response, suite)
    rec = {
        "suite": suite, "row": doc["row"], "in_doc": doc["in_doc"],
        "gold": doc["gold"], "pred": _to_class(suite, strict),
        "lenient_pred": _to_class(suite, lenient),
    }
    if suite == "mcq":
        rec["uid"] = doc["uid"]
    if suite == "score":
        rec["pred_score"] = strict
        rec["gold_score"] = doc["score"]
    return {name: rec for name in METRICS[suite]}


# ---------------------------------------------------------------------------
# Aggregations
# ---------------------------------------------------------------------------

def _classes(items):
    return YES_NO if items and items[0]["suite"] == "binary" else GRADES


def _f1(items, c, key="pred"):
    tp = sum(r["gold"] == c and r[key] == c for r in items)
    fp = sum(r["gold"] != c and r[key] == c for r in items)
    fn = sum(r["gold"] == c and r[key] != c for r in items)
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def _macro(items, key="pred"):
    if not items:
        return float("nan")
    cls = _classes(items)
    return sum(_f1(items, c, key) for c in cls) / len(cls)


def _unique(items):
    seen, out = set(), []
    for r in sorted(items, key=lambda r: r["row"]):
        if r["uid"] not in seen:
            seen.add(r["uid"])
            out.append(r)
    return out


def agg_macro_f1(items):
    return _macro(items)


def agg_accuracy(items):
    return sum(r["pred"] == r["gold"] for r in items) / len(items)


def agg_coverage(items):
    return sum(r["pred"] is not None for r in items) / len(items)


def agg_lenient_macro_f1(items):
    return _macro(items, "lenient_pred")


def agg_lenient_coverage(items):
    return sum(r["lenient_pred"] is not None for r in items) / len(items)


def agg_macro_f1_in_doc(items):
    return _macro([r for r in items if r["in_doc"]])


def agg_macro_f1_cross_doc(items):
    return _macro([r for r in items if not r["in_doc"]])


def agg_macro_f1_unique(items):
    return _macro(_unique(items))


def agg_accuracy_unique(items):
    return agg_accuracy(_unique(items))


def agg_f1_yes(items):
    return _f1(items, "yes")


def agg_f1_no(items):
    return _f1(items, "no")


def agg_f1_A(items):
    return _f1(items, "A")


def agg_f1_B(items):
    return _f1(items, "B")


def agg_f1_C(items):
    return _f1(items, "C")


def agg_f1_D(items):
    return _f1(items, "D")


def _scored(items):
    return [(r["pred_score"], r["gold_score"]) for r in items if r["pred_score"] is not None]


def agg_score_mae(items):
    s = _scored(items)
    return sum(abs(p - g) for p, g in s) / len(s) if s else float("nan")


def agg_score_pearson(items):
    s = _scored(items)
    if len(s) < 2:
        return float("nan")
    mp = sum(p for p, _ in s) / len(s)
    mg = sum(g for _, g in s) / len(s)
    cov = sum((p - mp) * (g - mg) for p, g in s)
    vp = sum((p - mp) ** 2 for p, _ in s)
    vg = sum((g - mg) ** 2 for _, g in s)
    return cov / math.sqrt(vp * vg) if vp and vg else float("nan")
