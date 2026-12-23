"""Helpers for the generative EconNLI tasks.

EconNLI: Guo & Yang, Findings of ACL 2024 (aclanthology.org/2024.findings-acl.58),
github.com/Irenehere/EconNLI.  Binary: can the premise event cause the hypothesis event?
Gold label 1 = "Yes", 0 = "No".

Two inputs:
  events - premise + hypothesis only (the paper's evaluation setup).
  topic  - the whole Wikipedia article the pair was extracted from + premise +
           hypothesis. WARNING: the article contains the source sentence of every
           positive pair, which leaks the label; see README.
"""

import functools
import os
import re

import datasets

LABELS = ("Yes", "No")
INVALID = "invalid"

# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

# Verbatim from DatasetEvaluation/zero-shot_model_evaluation.ipynb (the GPT-4 / ChatGPT
# cell; the odd runs of spaces come from the notebook's line continuations).
ZEROSHOT_EVENTS = (
    "Conduct inference on economic events. We provide a premise and a hypothesis, "
    "both of them are economical events. Infer  whether the premise can cause the "
    "happening of the hypothesis. Only answer 'Yes' or 'No'.          "
    "premise: {premise}, hypothesis: {hypothesis}, answer:"
)

# Verbatim from DatasetEvaluation/ICL_COT_model_evaluation.ipynb (`cot_prompt`):
# two hand-written demonstrations, then the test pair.
_COT_Q = (
    "### Question: Conduct inference on economic events. We provide a premise and a "
    "hypothesis,both of them are economic events. Infer whether the premise can cause "
    "the hypothesis to happen. Write the reasoning chain on the first line, and "
    "summarize the answer as 'Yes' or 'No' in the second line. "
)
COT_EVENTS = (
    "\n"
    + _COT_Q
    + "premise: demand increases, hypothesis: price increases. \n "
    "### Answer: When demand for a product or service increases, more people want to "
    "buy it. This creates a situation where there are more buyers than available "
    "supply, which leads to an increase in competition among buyers. As a result, "
    "sellers can raise their prices because they know that buyers are willing to pay "
    "more to get the product or service they want.\nYes.\n\n"
    + _COT_Q
    + "premise: government borrowing creates higher demand for credit in the financial "
    "markets,hypothesis: interest rates decreases across the market. \n "
    "### Answer:When the government borrows money, it creates higher demand for credit "
    "in the financial markets. This is because the government is competing with other "
    "borrowers for available funds, which can drive up interest rates. Therefore, it is "
    "unlikely that government borrowing would cause interest rates to decrease across "
    "the market. \n No. \n\n"
    + _COT_Q
    + "premise:{premise}, hypothesis: {hypothesis} \n \n### Answer:\n"
)

# Topic prompts (ours). Each part sits under its own "###" heading so the model can
# tell the article, the premise and the hypothesis apart. The task wording follows
# the paper's prompts.
_TOPIC_BODY = (
    "Conduct inference on economic events. You are given a Wikipedia article about an "
    "economic topic, a premise and a hypothesis. The premise and the hypothesis are "
    "both economic events. Using the article and your knowledge of economics, infer "
    "whether the premise can cause the hypothesis to happen.\n\n"
    "### Topic\n{topic}\n\n"
    "### Wikipedia article\n{article}\n\n"
    "### Premise\n{premise}\n\n"
    "### Hypothesis\n{hypothesis}\n\n"
    "### Question\nCan the premise cause the hypothesis to happen? "
)
ZEROSHOT_TOPIC = _TOPIC_BODY + "Only answer 'Yes' or 'No'."
COT_TOPIC = (
    _TOPIC_BODY
    + "Think step by step and write your reasoning first. Then, on the last line, "
    "give the final answer as 'Yes' or 'No'."
)

_TEMPLATES = {
    ("events", "zeroshot"): ZEROSHOT_EVENTS,
    ("events", "cot"): COT_EVENTS,
    ("topic", "zeroshot"): ZEROSHOT_TOPIC,
    ("topic", "cot"): COT_TOPIC,
}


def _fields(doc):
    return {
        "premise": doc["cause"],
        "hypothesis": doc["effect"],
        "topic": doc.get("topic", ""),
        "article": doc.get("article", ""),
    }


def doc_to_text_zeroshot(doc):
    return _TEMPLATES[(doc["input"], "zeroshot")].format(**_fields(doc))


def doc_to_text_cot(doc):
    return _TEMPLATES[(doc["input"], "cot")].format(**_fields(doc))


def doc_to_target(doc):
    return "Yes" if int(doc["label"]) == 1 else "No"


# --------------------------------------------------------------------------
# Data: events + Wikipedia articles
# --------------------------------------------------------------------------

WIKI_DIR = (
    "/lustre/scratch/shared-folders/investllm-project/data/benchmarks/econnli/"
    "Corpus/Wiki_Corpus"
)


@functools.lru_cache(maxsize=None)
def _wiki_titles():
    return tuple(f[:-4] for f in os.listdir(WIKI_DIR) if f.endswith(".txt"))


@functools.lru_cache(maxsize=None)
def resolve_title(raw):
    """Map a CSV `wiki_page` to its corpus file title.

    9 titles in the CSV have broken encoding ("2007?€?2008 financial crisis",
    "L??on Walras"): an en dash became "?€?" and an accented letter "??". Each
    of them matches exactly one corpus file when those are read as one character.
    """
    titles = _wiki_titles()
    if raw in titles:
        return raw
    pat = re.compile(
        "^" + re.escape(raw).replace(r"\?€\?", ".").replace(r"\?\?", ".") + "$")
    hits = [t for t in titles if pat.match(t)]
    if len(hits) != 1:
        raise ValueError(f"EconNLI: no unique Wikipedia file for {raw!r}: {hits}")
    return hits[0]


@functools.lru_cache(maxsize=None)
def _article(title):
    with open(os.path.join(WIKI_DIR, title + ".txt"), encoding="utf-8") as f:
        # The corpus text has runs of spaces left over from removed markup.
        return re.sub(r"[ \t]+", " ", f.read()).strip()


def _make_process_docs(mode):
    def _add(doc):
        out = {"cause": doc["cause"].strip(), "effect": doc["effect"].strip(), "input": mode}
        if mode == "topic":
            title = resolve_title(doc["wiki_page"])
            out.update(topic=title, article=_article(title))
        return out

    def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
        return dataset.map(_add, keep_in_memory=True, load_from_cache_file=False)

    return process_docs


# `input` selects the prompt template in doc_to_text_{zeroshot,cot}.
process_docs_events = _make_process_docs("events")
process_docs_topic = _make_process_docs("topic")


# --------------------------------------------------------------------------
# Answer parsing
# --------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_YESNO = r"(yes|no)\b"
_FIRST_RE = re.compile(r"^[\s\*\"'#>:\-]*" + _YESNO, re.IGNORECASE)
_ANSWER_RE = re.compile(
    r"answer\s*(?:is|:|：)?\s*[\*\"']*\s*" + _YESNO, re.IGNORECASE)


def _strip_think(response):
    text = _THINK_RE.sub("", response or "")
    if re.search(r"<think>", text, re.IGNORECASE):  # unterminated thinking block
        text = re.split(r"<think>", text, flags=re.IGNORECASE)[0]
    return text.strip()


def _first_word(text):
    m = _FIRST_RE.search(text)
    return m.group(1) if m else None


def _last_answer(text):
    hits = _ANSWER_RE.findall(text)
    return hits[-1] if hits else None


def _last_line(text):
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return None
    # The last line must *start or end* with yes/no ("Yes.", "**No**",
    # "So the premise can cause it: Yes"), not merely contain the word.
    line = lines[-1].strip(" \t*\"'`.!:#>-_()[]")
    m = re.match(r"(yes|no)\b", line, re.IGNORECASE) or re.search(
        r"\b(yes|no)$", line, re.IGNORECASE)
    return m.group(1) if m else None


def parse_label(response, cot=False):
    """Return 'Yes', 'No' or 'invalid'.

    zero-shot: first word (the repo's rule), then the last "Answer: yes/no".
    CoT:       last "Answer: yes/no", then the last line if it names exactly one of
               yes/no (the repo's rule), then the first word.
    A bare yes/no inside the reasoning is never used ("there is no evidence ...").
    """
    text = _strip_think(response)
    if not text:
        return INVALID
    order = (_last_answer, _last_line, _first_word) if cot else (_first_word, _last_answer)
    for fn in order:
        hit = fn(text)
        if hit:
            return hit.capitalize()
    return INVALID


# --------------------------------------------------------------------------
# Results / aggregation
# --------------------------------------------------------------------------

def _results(doc, results, cot):
    pred = parse_label(results[0], cot=cot)
    gold = doc_to_target(doc)
    pair = (gold, pred)
    return {
        "macro_f1": pair,
        "macro_f1_paper": pair,
        "acc": float(pred == gold),
        "f1_yes": pair,
        "f1_no": pair,
        "precision_yes": pair,
        "recall_yes": pair,
        "yes_rate": float(pred == "Yes"),
        "invalid_rate": float(pred == INVALID),
    }


def process_results_zeroshot(doc, results):
    return _results(doc, results, cot=False)


def process_results_cot(doc, results):
    return _results(doc, results, cot=True)


def _prf(pairs, label):
    tp = sum(1 for g, p in pairs if g == label and p == label)
    n_pred = sum(1 for _, p in pairs if p == label)
    n_gold = sum(1 for g, _ in pairs if g == label)
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_gold if n_gold else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def macro_f1(items):
    # Strict: an invalid output is a wrong prediction for its gold class.
    return (_prf(items, "Yes")[2] + _prf(items, "No")[2]) / 2


def macro_f1_paper(items):
    # The repo's protocol: outputs that are neither yes nor no are dropped.
    kept = [(g, p) for g, p in items if p != INVALID]
    return macro_f1(kept) if kept else float("nan")


def f1_yes(items):
    return _prf(items, "Yes")[2]


def f1_no(items):
    return _prf(items, "No")[2]


def precision_yes(items):
    return _prf(items, "Yes")[0]


def recall_yes(items):
    return _prf(items, "Yes")[1]
