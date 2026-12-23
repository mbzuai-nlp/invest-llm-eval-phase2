"""Helpers for the generative Financial CRAB tasks (lm-evaluation-harness).

Dataset: financial-crab-dev-eval-20261119-v1 (10 financial stories, provisional
dual-LLM references, 0 human-verified). Adapts CRAB (Romanou et al., EMNLP 2023,
https://arxiv.org/abs/2311.04284) to finance.

Parity with the bundle's own runner (scripts/run_eval.py + scripts/score.py):
  * The bundle's scripts/common.py is imported by file path. SYSTEM prompt, the
    user-turn JSON (`messages()`) and the strict answer parser (`parse_answer()`)
    are therefore byte-identical to the official runner.
  * Inference only sees question + case files. References are joined in
    process_docs and used only in process_results.
  * Official metrics are computed on *valid* responses only (score.py convention);
    `coverage` reports the valid share. `*_all` variants count invalid as wrong.

Each process_results call returns the same per-doc record under every metric
name; the aggregation functions below compute corpus-level numbers from them.
"""

import importlib.util
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import datasets

DATA_ROOT = Path(
    "/lustre/scratch/shared-folders/investllm-project/data/benchmarks/financial_crab"
)

_spec = importlib.util.spec_from_file_location(
    "financial_crab_common", DATA_ROOT / "scripts" / "common.py"
)
crab = importlib.util.module_from_spec(_spec)
_old_flag = sys.dont_write_bytecode
sys.dont_write_bytecode = True  # never write __pycache__ into the shared dataset bundle
try:
    _spec.loader.exec_module(crab)
finally:
    sys.dont_write_bytecode = _old_flag

GRADES = list(crab.GRADES)  # ["A", "B", "C", "D"]
FAMILIES = list(crab.FAMILIES)
SYSTEM_PROMPT = crab.SYSTEM


# ---------------------------------------------------------------------------
# Docs: keep only flat fields in the HF dataset; prompts are rebuilt from the
# raw JSONL row so nested-struct normalisation by `datasets` cannot alter them.
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _raw_questions(suite):
    return {q["id"]: q for q in crab.load_questions(suite)}


@lru_cache(maxsize=None)
def _refs(suite):
    return {r["id"]: r for r in crab.jsonl(DATA_ROOT / "references" / f"{suite}.jsonl")}


@lru_cache(maxsize=None)
def _dual():
    return {r["id"]: r for r in crab.jsonl(DATA_ROOT / "references" / "dual_annotations.jsonl")}


def _build(dataset, suite, ref_fn):
    raw = _raw_questions(suite)
    rows = []
    for ident in dataset["id"]:
        q = raw[ident]
        row = {"id": ident, "case": q["case"], "suite": suite, "task": q["task"],
               "system_prompt": SYSTEM_PROMPT}
        row.update(ref_fn(ident))
        rows.append(row)
    return datasets.Dataset.from_list(rows)


def process_docs_core_strength(dataset):
    refs = _refs("core_strength")
    return _build(dataset, "core_strength", lambda i: {
        "gold": refs[i]["answer"], "gold_family": refs[i]["relation_family"]})


def process_docs_cause_selection(dataset):
    refs = _refs("cause_selection")
    return _build(dataset, "cause_selection", lambda i: {
        "gold": refs[i]["answer"], "gold_family": ""})


def process_docs_all_pairs(dataset):
    dual = _dual()
    return _build(dataset, "all_pairs", lambda i: {
        "gold": "",  # no merged gold on all_pairs
        "gold_family": "",
        "fable_class": dual[i]["fable"]["class"],
        "fable_family": dual[i]["fable"]["relation_family"],
        "astra_class": dual[i]["astra"]["class"],
        "astra_family": dual[i]["astra"]["relation_family"]})


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def _messages(doc):
    return crab.messages(_raw_questions(doc["suite"])[doc["id"]])


def doc_to_text(doc):
    """User turn only; the system prompt is sent via `description` (system role)."""
    return _messages(doc)[1]["content"]


def doc_to_text_nosys(doc):
    """System prompt merged into the user turn, for chat templates without a system role."""
    m = _messages(doc)
    return m[0]["content"] + "\n\n" + m[1]["content"]


def doc_to_target(doc):
    if doc["suite"] == "all_pairs":
        return json.dumps({"fable": doc["fable_class"], "astra": doc["astra_class"]})
    if doc["suite"] == "core_strength":
        return json.dumps({"relation_family": doc["gold_family"], "answer": doc["gold"]})
    return json.dumps({"answer": doc["gold"]})


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

_DECODER = json.JSONDecoder()


def parse_official(response, task):
    """Bundle parser (strict: whole response must be one JSON object after
    removing <think> blocks and code fences). Returns (parsed | None, reason)."""
    try:
        return crab.parse_answer(response, task), "ok"
    except ValueError as error:
        return None, str(error)


# A response that is only a letter, e.g. `B`, `"B"`, `**B**`, `Answer: B`, `Final answer: B.`
_BARE_RE = re.compile(r"[\s\*\"'`]*(?:final\s+answer|answer)?\s*[:\-]?\s*[\*\"'`\s]*([A-Za-z])[\s\*\"'`\.\)]*", re.I)


def parse_lenient(response, task):
    """Diagnostic parser (never used by the official metrics). Accepts, in order:
    1. the last JSON object anywhere in the answer with a valid `answer` key
       (case-insensitive; relation_family is not required);
    2. a response that is nothing but a letter (`B`, `Answer: B`, `**B**`).
    """
    text = re.sub(r"<think>.*?</think>", "", response or "", flags=re.S)
    if "<think>" in text:
        return None
    allowed = GRADES + (["U"] if task == "strength" else [])
    found = None
    i = 0
    while i < len(text):
        if text[i] == "{":
            try:
                obj, end = _DECODER.raw_decode(text, i)
            except json.JSONDecodeError:
                i += 1
                continue
            if isinstance(obj, dict) and str(obj.get("answer", "")).strip().upper() in allowed:
                found = {"answer": str(obj["answer"]).strip().upper(),
                         "relation_family": obj.get("relation_family")}
            i = end
            continue
        i += 1
    if found is None:
        m = _BARE_RE.fullmatch(text.strip())
        if m and m.group(1).upper() in allowed:
            found = {"answer": m.group(1).upper(), "relation_family": None}
    return found


def process_results(doc, results):
    response = results[0] if results else ""
    parsed, reason = parse_official(response, doc["task"])
    lenient = parse_lenient(response, doc["task"])
    rec = {
        "id": doc["id"], "case": doc["case"], "gold": doc["gold"], "gold_family": doc["gold_family"],
        "valid": parsed is not None, "parse_status": reason,
        "pred": parsed["answer"] if parsed else None,
        "pred_family": parsed.get("relation_family") if parsed else None,
        "lenient_pred": lenient["answer"] if lenient else None,
    }
    if doc["suite"] == "all_pairs":
        rec.update(fable=doc["fable_class"], astra=doc["astra_class"])
    names = {
        "core_strength": ["macro_f1", "agreement", "coverage", "macro_f1_all", "agreement_all",
                          "f1_A", "f1_B", "f1_C", "f1_D", "causal_detection_f1",
                          "relation_family_agreement", "abstain_rate", "mean_case_agreement",
                          "lenient_macro_f1_all", "lenient_coverage"],
        "cause_selection": ["accuracy", "coverage", "accuracy_all", "lenient_accuracy_all",
                            "lenient_coverage"],
        "all_pairs": ["fable_agreement_abcd", "fable_macro_f1_abcd", "fable_agreement_with_u",
                      "astra_agreement_abcd", "astra_macro_f1_abcd", "astra_agreement_with_u",
                      "coverage", "abstain_rate"],
    }[doc["suite"]]
    return {name: rec for name in names}


# ---------------------------------------------------------------------------
# Aggregations (definitions mirror scripts/common.py::metrics and score.py)
# ---------------------------------------------------------------------------

def _per_class(gold, pred, classes):
    out = {}
    for c in classes:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        out[c] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return out


def _macro_f1(gold, pred, classes=GRADES):
    if not gold:
        return 0.0
    return sum(_per_class(gold, pred, classes).values()) / len(classes)


def _acc(gold, pred):
    return sum(g == p for g, p in zip(gold, pred)) / len(gold) if gold else 0.0


def _valid(items):
    return [r for r in items if r["valid"]]


# -- core_strength / cause_selection (valid scope = official) --
def agg_macro_f1(items):
    v = _valid(items)
    return _macro_f1([r["gold"] for r in v], [r["pred"] for r in v])


def agg_agreement(items):
    v = _valid(items)
    return _acc([r["gold"] for r in v], [r["pred"] for r in v])


def agg_coverage(items):
    return len(_valid(items)) / len(items) if items else 0.0


# -- all-items scope: invalid response counts as wrong --
def agg_macro_f1_all(items):
    return _macro_f1([r["gold"] for r in items], [r["pred"] or "INVALID" for r in items])


def agg_agreement_all(items):
    return _acc([r["gold"] for r in items], [r["pred"] or "INVALID" for r in items])


# cause_selection names: accuracy == agreement (choice letter match)
def agg_accuracy(items):
    return agg_agreement(items)


def agg_accuracy_all(items):
    return agg_agreement_all(items)


def agg_lenient_macro_f1_all(items):
    return _macro_f1([r["gold"] for r in items], [r["lenient_pred"] or "INVALID" for r in items])


def agg_lenient_accuracy_all(items):
    return _acc([r["gold"] for r in items], [r["lenient_pred"] or "INVALID" for r in items])


def agg_lenient_coverage(items):
    return sum(r["lenient_pred"] is not None for r in items) / len(items) if items else 0.0


def _class_f1(c):
    def agg(items):
        v = _valid(items)
        return _per_class([r["gold"] for r in v], [r["pred"] for r in v], [c])[c]
    agg.__name__ = f"agg_f1_{c}"
    return agg


agg_f1_A, agg_f1_B, agg_f1_C, agg_f1_D = (_class_f1(c) for c in GRADES)


def agg_causal_detection_f1(items):
    """Binary F1, positive = any causal grade (A/B/C) vs D. U counts as not-positive."""
    v = _valid(items)
    g = ["pos" if r["gold"] in ("A", "B", "C") else "neg" for r in v]
    p = ["pos" if r["pred"] in ("A", "B", "C") else "neg" for r in v]
    return _per_class(g, p, ["pos"])["pos"]


def agg_relation_family_agreement(items):
    v = _valid(items)
    return sum(r["pred_family"] == r["gold_family"] for r in v) / len(v) if v else 0.0


def agg_abstain_rate(items):
    v = _valid(items)
    return sum(r["pred"] == "U" for r in v) / len(v) if v else 0.0


def agg_mean_case_agreement(items):
    v = _valid(items)
    cases = sorted({r["case"] for r in v})
    if not cases:
        return 0.0
    return sum(_acc([r["gold"] for r in v if r["case"] == c],
                    [r["pred"] for r in v if r["case"] == c]) for c in cases) / len(cases)


# -- all_pairs: compared with each teacher separately (score.py `each_teacher`) --
def _teacher_aggs(t):
    def abcd_agreement(items):
        v = [r for r in _valid(items) if r[t] in GRADES]
        return _acc([r[t] for r in v], [r["pred"] for r in v])

    def abcd_macro_f1(items):
        v = [r for r in _valid(items) if r[t] in GRADES]
        return _macro_f1([r[t] for r in v], [r["pred"] for r in v])

    def with_u_agreement(items):
        v = _valid(items)
        return _acc([r[t] for r in v], [r["pred"] for r in v])

    return abcd_agreement, abcd_macro_f1, with_u_agreement


agg_fable_agreement_abcd, agg_fable_macro_f1_abcd, agg_fable_agreement_with_u = _teacher_aggs("fable")
agg_astra_agreement_abcd, agg_astra_macro_f1_abcd, agg_astra_agreement_with_u = _teacher_aggs("astra")
