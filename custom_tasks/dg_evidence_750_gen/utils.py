"""Helpers for the generative DG-Evidence-750 tasks.

DG-Evidence-750: Park et al., FinNLP 2026, "Relevant Is Not Enough: Expert-Audited
Decision-Grade Web Evidence for Financial Fact Verification".
github.com/dweebee/dg-evidence-750

Two tasks:
  dg_evidence_pair  - label one (claim, passage) pair:
                      IRRELEVANT (0) / INSUFFICIENT (1) / SUPPORTS (2) / REFUTES (3)
  dg_evidence_rank  - pick the best of a claim's 5 passages (paper's P@1 setting)

The paper evaluates no LLMs, so both prompts are ours. The label definitions follow
the paper's annotation guidelines (Section 3 and Appendix B), and the prompt shows
what the annotators saw: claim, cutoff date, passage, and source title/domain/date.
"""

import re

LABELS = ["IRRELEVANT", "INSUFFICIENT", "SUPPORTS", "REFUTES"]
INVALID = "INVALID"

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_CRITERIA = (
    "A passage is decision-grade only if, on its own, it matches the claim's entity, "
    "metric, time period, geography, currency and comparison, and contains enough "
    "information to establish or contradict the claimed value or relation. For a "
    "multi-part claim, support requires evidence for every necessary part, while a "
    "contradiction of one necessary part is enough to refute it. Forecasts, proposals, "
    "estimates and targets are not realised outcomes. Wording that only states a verdict "
    "(e.g. \"this claim is false\") is not evidence by itself. Judge only from the passage, "
    "not from your own knowledge."
)

PAIR_PROMPT = (
    "You are a financial fact-checking analyst. Decide how useful a single web passage "
    "is, on its own, for verifying a claim.\n\n"
    "Claim: {claim}\n"
    "Claim date (evidence cutoff): {claim_date}\n\n"
    "Passage source: {source_title} ({domain}, {source_date})\n"
    "Passage: {passage}\n\n"
    "Labels:\n"
    "- IRRELEVANT: the passage is not about the claim.\n"
    "- INSUFFICIENT: the passage is on topic but cannot, on its own, establish or "
    "contradict the claim (e.g. a different period, metric, entity, geography or "
    "currency, or only part of what the claim needs).\n"
    "- SUPPORTS: the passage is decision-grade and establishes that the claim is true.\n"
    "- REFUTES: the passage is decision-grade and establishes that the claim is false.\n\n"
    + _CRITERIA + "\n\n"
    "Think briefly if needed, then end with a final line in the format:\n"
    "Answer: <IRRELEVANT | INSUFFICIENT | SUPPORTS | REFUTES>"
)

RANK_PROMPT_HEAD = (
    "You are a financial fact-checking analyst. Below are five web passages retrieved "
    "for a claim. Select the ONE passage that is most decision-grade: the passage that "
    "best supports or refutes the claim on its own.\n\n"
    + _CRITERIA + "\n"
    "If no passage is fully sufficient, select the one that comes closest.\n\n"
    "Claim: {claim}\n"
    "Claim date (evidence cutoff): {claim_date}\n"
)
RANK_PROMPT_TAIL = (
    "\nThink briefly if needed, then end with a final line in the format:\n"
    "Answer: <passage number 1-5>"
)


def doc_to_text_pair(doc):
    return PAIR_PROMPT.format(**{k: str(doc[k]).strip() for k in
                                 ("claim", "claim_date", "source_title", "domain",
                                  "source_date", "passage")})


def doc_to_target_pair(doc):
    return doc["label_name"]


def doc_to_text_rank(doc):
    parts = [RANK_PROMPT_HEAD.format(claim=doc["claim"].strip(), claim_date=doc["claim_date"])]
    for i, p in enumerate(doc["passages"], 1):
        parts.append(
            f"\n[Passage {i}] Source: {p['source_title'].strip()} "
            f"({p['domain']}, {p['source_date']})\n{p['passage'].strip()}\n"
        )
    parts.append(RANK_PROMPT_TAIL)
    return "".join(parts)


def doc_to_target_rank(doc):
    best = [i + 1 for i, l in enumerate(doc["labels"]) if l >= 2]
    return str(best[0]) if best else "none"


# ---------------------------------------------------------------------------
# Answer parsing
# ---------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_PAIR_WORD = (
    r"(irrelevant|not\s+relevant|relevant\s+but\s+insufficient|insufficient|"
    r"decision[-\s]grade\s+support|decision[-\s]grade\s+refute|supports?|refutes?)"
)
_PAIR_ANSWER_RE = re.compile(r"answer\s*[:：][\s\*\"'`\[<(]*" + _PAIR_WORD, re.IGNORECASE)
_PAIR_ANY_RE = re.compile(r"\b" + _PAIR_WORD + r"\b", re.IGNORECASE)
_RANK_ANSWER_RE = re.compile(r"answer\s*[:：][\s\*\"'`\[<(]*(?:passage\s*)?#?\s*([1-5])\b", re.IGNORECASE)
_RANK_ANY_RE = re.compile(r"\bpassage\s*#?\s*([1-5])\b", re.IGNORECASE)


def _clean(response):
    text = _THINK_RE.sub("", response or "")
    if re.search(r"<think>", text, re.IGNORECASE):  # unterminated thinking block
        text = re.split(r"<think>", text, flags=re.IGNORECASE)[0]
    return text.strip()


def _norm_pair(word):
    w = word.lower()
    if w.startswith(("irrelevant", "not")):
        return "IRRELEVANT"
    if "insufficient" in w:
        return "INSUFFICIENT"
    if "support" in w:
        return "SUPPORTS"
    return "REFUTES"


def parse_pair(response):
    text = _clean(response)
    if not text:
        return INVALID
    hits = _PAIR_ANSWER_RE.findall(text)
    if hits:
        return _norm_pair(hits[-1])
    bare = re.sub(r"[\s*`\"'.:]+", " ", text).strip().upper()
    if bare in LABELS:
        return bare
    hits = _PAIR_ANY_RE.findall(text)
    return _norm_pair(hits[-1]) if hits else INVALID


def parse_rank(response):
    """Return the chosen passage number (1-5) or None."""
    text = _clean(response)
    if not text:
        return None
    for pat in (_RANK_ANSWER_RE, _RANK_ANY_RE):
        hits = pat.findall(text)
        if hits:
            return int(hits[-1])
    if re.fullmatch(r"[\s*\[\]().#]*([1-5])[\s*\[\]().]*", text):
        return int(re.search(r"[1-5]", text).group())
    return None


# ---------------------------------------------------------------------------
# Pair task: results + aggregations
# ---------------------------------------------------------------------------

# 3-way FEVER view: a passage that can't decide the claim (0 or 1) = NOT ENOUGH INFO
_FEVER = {"IRRELEVANT": "NEI", "INSUFFICIENT": "NEI", "SUPPORTS": "SUPPORTS", "REFUTES": "REFUTES"}
_REL = {"IRRELEVANT": 0, "INSUFFICIENT": 1, "SUPPORTS": 1, "REFUTES": 1}   # paper's R(y)
_DG = {"IRRELEVANT": 0, "INSUFFICIENT": 0, "SUPPORTS": 1, "REFUTES": 1}    # paper's D(y)
_RECALL = {"IRRELEVANT": "recall_irrelevant", "INSUFFICIENT": "recall_insufficient",
           "SUPPORTS": "recall_supports", "REFUTES": "recall_refutes"}


def process_results_pair(doc, results):
    pred = parse_pair(results[0])
    gold = doc["label_name"]
    out = {
        # 4-class
        "acc": float(pred == gold),
        "macro_f1": (gold, pred),
        "kappa": (gold, pred),
        "invalid_rate": float(pred == INVALID),
        # 3-way FEVER view (0/1 -> NEI)
        "fever3_acc": float(_FEVER.get(pred) == _FEVER[gold]),
        "fever3_macro_f1": (_FEVER[gold], _FEVER.get(pred, INVALID)),
        # binary relevance (labels 1-3 vs 0) and decision-grade (labels 2-3 vs 0-1)
        "rel_acc": float(_REL.get(pred) == _REL[gold]),
        "rel_kappa": (_REL[gold], _REL.get(pred, INVALID)),
        "rel_f1": (_REL[gold], _REL.get(pred, INVALID)),
        "dg_acc": float(_DG.get(pred) == _DG[gold]),
        "dg_kappa": (_DG[gold], _DG.get(pred, INVALID)),
        "dg_f1": (_DG[gold], _DG.get(pred, INVALID)),
    }
    for m in _RECALL.values():
        out[m] = None
    out[_RECALL[gold]] = float(pred == gold)
    return out


def _f1(items, positive):
    tp = sum(1 for g, p in items if g == positive and p == positive)
    fp = sum(1 for g, p in items if g != positive and p == positive)
    fn = sum(1 for g, p in items if g == positive and p != positive)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def macro_f1_agg(items):
    classes = sorted({g for g, _ in items}, key=str)  # gold classes only; INVALID = wrong
    return sum(_f1(items, c) for c in classes) / len(classes)


def positive_f1_agg(items):
    """F1 of the positive class (1) for the binary relevance / decision-grade views."""
    return _f1(items, 1)


def kappa_agg(items):
    """Cohen's kappa between gold and predicted labels (comparable to the paper's
    inter-annotator kappa). INVALID is kept as its own category."""
    n = len(items)
    if n == 0:
        return float("nan")
    po = sum(1 for g, p in items if g == p) / n
    cats = {g for g, _ in items} | {p for _, p in items}
    pe = sum((sum(1 for g, _ in items if g == c) / n) * (sum(1 for _, p in items if p == c) / n)
             for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def mean_skip_none(items):
    vals = [x for x in items if x is not None]
    return sum(vals) / len(vals) if vals else float("nan")


# ---------------------------------------------------------------------------
# Rank task: results
# ---------------------------------------------------------------------------

def process_results_rank(doc, results):
    choice = parse_rank(results[0])
    labels = doc["labels"]
    picked = labels[choice - 1] if choice else None
    dg_hit = float(picked is not None and picked >= 2)
    return {
        # paper's primary metric: decision-grade P@1 over all 150 claims
        "dg_p1": dg_hit,
        # same, only on the 77 claims whose pool has a decision-grade passage
        # (paper: "recovery at k=1")
        "dg_p1_available": dg_hit if doc["has_decision_grade"] else None,
        # relevance P@1: picked passage is at least relevant (labels 1-3)
        "rel_p1": float(picked is not None and picked >= 1),
        "invalid_rate": float(choice is None),
    }
