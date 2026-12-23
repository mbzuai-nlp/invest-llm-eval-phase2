"""Helpers for the generative FinDVer tasks.

FinDVer: Zhao et al., EMNLP 2024 (arXiv 2411.05764), github.com/yilunzhao/FinDVer
Binary claim verification over 10-K/10-Q filings: label 'entailed' or 'refuted'.

Prompts and context formatting follow the official repo (utils/model_input_utils.py)
word for word. Answer extraction is a deterministic regex parser instead of the
paper's GPT-4o-mini extractor (see README).
"""

import functools
import json
import os
import re

import datasets

FINDVER_DIR = "/lustre/scratch/shared-folders/investllm-project/data/benchmarks/findver"
REPORTS_DIR = os.path.join(FINDVER_DIR, "financial_reports")
# Paper's main RAG setting: OpenAI text-embedding-3-large, top-10 (pre-computed by the authors).
RETRIEVAL_FILE = os.path.join(
    FINDVER_DIR, "outputs", "{split}_outputs", "retriever_output", "top_10",
    "text-embedding-3-large.json",
)

LABELS = ("entailed", "refuted")
INVALID = "invalid"
# data `subset` value -> skill name used in metric names (paper: FDV-IE / FDV-MATH / FDV-KNOW)
SKILLS = {"ie": "ie", "numeric": "math", "knowledge": "know"}

# --------------------------------------------------------------------------
# Prompts: copied verbatim from the official repo (utils/model_input_utils.py).
#
# The repo sends SYSTEM as a system message, except for models whose chat template
# has no system role (Mistral, Gemma, ...), where it sends SYSTEM + "\n" + USER as
# one user turn. We always use the merged form: lm-eval silently DROPS the system
# message when a chat template rejects it, which would lose the instructions
# (including the required "Therefore, the statement is ..." ending).
# --------------------------------------------------------------------------

SYSTEM_COT = """As a financial expert, your task is to assess the truthfulness of the given statement by determining whether it is entailed or refuted based on the provided financial document. Follow these steps:
1. Carefully read the given context and the statement. 
2. Analyze the document, focusing on the relevant financial data or facts that related to the statement.
3. Document each step of your reasoning process to ensure your assessment is clear and thorough.
4. Conclude your analysis with a final determination. In your last sentence, clearly state your conclusion in the following format: "Therefore, the statement is {entailment_label}." Replace {entailment_label} with either 'entailed' (if the statement is supported by the document) or 'refuted' (if the statement contradicts the document)."""

SYSTEM_DO = """As a financial expert, your task is to assess the truthfulness of the given statement by determining whether it is entailed or refuted based on the provided financial document. You should directly output the entailment label ("entailed" or "refuted") without any intermediate steps."""

COT_SUFFIX = "Let's think step by step to verify the given statement."
DO_SUFFIX = (
    "Directly output the entailment label ('entailed' or 'refuted') based on the "
    "given statement and the document."
)


def user_prompt(doc, suffix):
    """User turn exactly as built by the repo's prepare_*_model_input()."""
    return (
        "Financial Document:\n" + doc["context"] + "\n\n"
        + f"Statement to verify: {doc['statement']}\n\n" + suffix
    )


def doc_to_text_cot(doc):
    return SYSTEM_COT + "\n\n" + user_prompt(doc, COT_SUFFIX)


def doc_to_text_do(doc):
    return SYSTEM_DO + "\n\n" + user_prompt(doc, DO_SUFFIX)


def doc_to_target(doc):
    return "entailed" if _as_bool(doc["entailment_label"]) else "refuted"


# --------------------------------------------------------------------------
# Context construction
# --------------------------------------------------------------------------

def _as_bool(x):
    return x if isinstance(x, bool) else str(x).strip().lower() == "true"


@functools.lru_cache(maxsize=None)
def _report_paragraphs(report):
    with open(os.path.join(REPORTS_DIR, os.path.basename(report))) as f:
        return tuple(p["context"] for p in json.load(f)["context"])


@functools.lru_cache(maxsize=None)
def _retrieval(split):
    with open(RETRIEVAL_FILE.format(split=split)) as f:
        return {r["example_id"]: list(r["retrieved_context"]) for r in json.load(f)}


def _selected_context(report, ids):
    # Same format as the repo's get_context(): tables are inline markdown paragraphs.
    paras = _report_paragraphs(report)
    return "\n".join(f"[paragraph id = {i}] {paras[i]}" for i in ids)


def _full_context(report):
    # Same as the repo's prepare_input_document() (long-context setting).
    paras = _report_paragraphs(report)
    return "".join(f"[paragraph id = {i}] {p}\n" for i, p in enumerate(paras))


def _make_process_docs(setting):
    def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
        def _add(doc):
            if setting == "rag":
                ids = _retrieval(doc["split"])[doc["example_id"]]
                ctx = _selected_context(doc["report"], ids)
            elif setting == "oracle":
                ctx = _selected_context(doc["report"], list(doc["relevant_context"]))
            else:
                ctx = _full_context(doc["report"])
            return {"context": ctx}

        # Keep in memory: the long-context docs are ~50K tokens each, so don't write
        # a fresh copy to the HF datasets cache on every run.
        return dataset.map(_add, keep_in_memory=True, load_from_cache_file=False)

    return process_docs


process_docs_rag = _make_process_docs("rag")
process_docs_oracle = _make_process_docs("oracle")
process_docs_longctx = _make_process_docs("longctx")


# --------------------------------------------------------------------------
# Answer parsing
# --------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# Optional hedge/negation before the label word: "not entailed", "partially entailed".
_PREFIX = r"(?:(not|partially|partly|only\s+partially|not\s+fully|not\s+entirely)\s+)?"
_LABEL = r"(entail(?:ed|s|ment)?|refut(?:ed|es|e))"
_SYNONYM = r"(true|correct|accurate|supported|false|incorrect|inaccurate|contradicted|unsupported)"
_COPULA = r"(?:statement|claim)\s+(?:is|should\s+be|can\s+be)\s+\**\s*['\"]?"
# 1) "Therefore, the statement is entailed." (the format the CoT prompt asks for)
_CONCLUSION_RE = re.compile(_COPULA + _PREFIX + _LABEL + r"\b", re.IGNORECASE)
# 2) "Answer: refuted" / "Label: entailed"
_ANSWER_RE = re.compile(
    r"(?:answer|label|conclusion)\s*[:：]\s*\**\s*['\"]?" + _PREFIX + _LABEL + r"\b", re.IGNORECASE)
# 3) "the statement is true / incorrect" (what GPT-4o-mini maps in the paper's extractor)
_SYNONYM_RE = re.compile(_COPULA + _PREFIX + _SYNONYM + r"\b", re.IGNORECASE)
# 4) Any label word at all (last one).
_ANY_RE = re.compile(_PREFIX + _LABEL + r"\b", re.IGNORECASE)

_NEGATIVE_WORDS = ("refut", "false", "incorrect", "inaccurate", "contradicted", "unsupported")


def _norm(prefix, word):
    negative = word.lower().startswith(_NEGATIVE_WORDS)
    if prefix:  # "not entailed", "partially true" -> refuted; "not refuted" -> entailed
        return "entailed" if negative and prefix.lower() == "not" else "refuted"
    return "refuted" if negative else "entailed"


def parse_label(response):
    text = _THINK_RE.sub("", response or "")
    if re.search(r"<think>", text, re.IGNORECASE):  # unterminated thinking block
        text = re.split(r"<think>", text, flags=re.IGNORECASE)[0]
    text = text.strip()
    if not text:
        return INVALID
    # Last explicit conclusion wins; CoT text often mentions both labels earlier.
    for pat in (_CONCLUSION_RE, _ANSWER_RE, _SYNONYM_RE, _ANY_RE):
        hits = pat.findall(text)
        if hits:
            return _norm(*hits[-1])
    return INVALID


# --------------------------------------------------------------------------
# Results / aggregation
# --------------------------------------------------------------------------

METRIC_NAMES = (
    ["acc", "acc_paper", "invalid_rate"]
    + [f"acc_{s}" for s in SKILLS.values()]
    + [f"acc_paper_{s}" for s in SKILLS.values()]
)


def process_results(doc, results):
    pred = parse_label(results[0])
    gold = doc_to_target(doc)
    strict = float(pred == gold)
    # Paper protocol: an unparseable output gets a random label -> expected score 0.5.
    paper = 0.5 if pred == INVALID else strict
    skill = SKILLS[doc["subset"]]

    out = {m: None for m in METRIC_NAMES}  # None = not in this skill; skipped in aggregation
    out.update({
        "acc": strict,
        "acc_paper": paper,
        "invalid_rate": float(pred == INVALID),
        f"acc_{skill}": strict,
        f"acc_paper_{skill}": paper,
    })
    return out


def mean_skip_none(items):
    vals = [x for x in items if x is not None]
    return sum(vals) / len(vals) if vals else float("nan")
