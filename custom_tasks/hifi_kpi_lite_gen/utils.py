"""Helpers for the generative HiFi-KPI-Lite structured KPI extraction task.

Paper: Aavang et al., "HiFi-KPI: A Dataset for Hierarchical KPI Extraction from
Earnings Filings", LREC 2026 (https://aclanthology.org/2026.lrec-1.30/).
Data:  HF AAU-NLP/hifi-kpi-lite (CC BY 4.0), revision e5d3185e.

The model reads one SEC 10-K/10-Q paragraph and returns a JSON list of entities,
each with label, start/end date of the period, currency/unit and value.

Scoring follows the paper (Table 5 + Appendix A):
  * Full-entity P / R / F1 / Jaccard, micro-pooled over the split. A predicted
    entity is correct only if all five fields equal a gold entity (multiset
    matching per paragraph). Jaccard = TP / (TP + FP + FN); this reproduces the
    paper's numbers (e.g. F1 0.440 <-> Jaccard 0.282).
  * Label-only Macro-F1: per-paragraph multiset of labels; unmatched predicted
    labels are FPs, unmatched gold labels are FNs; macro over labels that occur
    in the gold set (labels only predicted are excluded).
The paper publishes no scorer, so normalisation choices are documented in the
README (exact match after light normalisation; float compare at 6 sig. digits).
"""

import json
import math
import re
from collections import Counter

LABELS = ["revenues", "earnings", "eps", "ebit", "XBRL-OOS"]
KPI_LABELS = ["revenues", "earnings", "eps", "ebit"]

# ---------------------------------------------------------------------------
# Prompt: Appendix B system prompt, transcribed from the PDF (typographic
# minus signs / bold markers restored to ASCII Markdown). The paper does not
# give the user turn; we use "Text: <paragraph>", matching the in-prompt example.
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """###################
### System Prompt ###
###################
You are an expert data extraction assistant. Your task is to read a given text and extract financial or entity-related information. For each entity found in the text, extract:
- **value**: numerical representation;
- **currency_/_unit**: currency most often USD, shares, EUR, CAD, etc.;
- **label**: revenues, earnings, eps, ebit, or XBRL-OOS (if it is none of the others);
- **start_date_for_period**: (if available)
- **end_date_for_period**: (if available)
If no relevant data is found, return an empty list. Otherwise, return a json line of one or more dictionaries after the "entities" key, each containing these fields exactly:
[
{
"entities": [
{
"label": "<extracted label>",
"start_date_for_period": "<YYYY-MM-DD>",
"end_date_for_period": "<YYYY-MM-DD>",
"currency_/_unit": "<unit or currency>",
"value": <numeric value>
}
]
}
]
No additional commentary or text should be included, only valid JSON.
Example:
Text: The Company has incurred losses since 2008 resulting from a combination of: declining net interest income, as our loan portfolio decreased from $109.8 million at December 31, 2008 to $62.3 million at December 31, 2016; increased provisions for loan losses between 2009 and 2012; and increasing non-interest expense related to professional fees and repossessed asset write-downs and costs. The Company recently incurred net losses of $866 for the nine months ended September 30, 2017 and $1,260 during the year ended December 31, 2016. Our interest income for the nine months ended September 30, 2017 has increased with the increase in the balance of our loan portfolio, however, this growth has also resulted in an increase to our provision for loan losses. Our non-interest expense has also increased for compensation and occupancy cost and includes costs for problem asset resolution at the beginning of the year. The loss for 2016 was largely a result of our net interest income reflecting the low balance of our loan portfolio, increasing professional fees for problem asset resolution and additional costs associated with operating as a public company. Non-interest expense for 2016 was also impacted by an operational loss not reimbursable from our insurance.
[
{
"entities": [
{
"label": "XBRL-OOS",
"start_date_for_period": "2008-12-31",
"end_date_for_period": "2008-12-31",
"currency_/_unit": "USD",
"value": 109800000.0
},
{
"label": "XBRL-OOS",
"start_date_for_period": "2016-12-31",
"end_date_for_period": "2016-12-31",
"currency_/_unit": "USD",
"value": 62300000.0
},
{
"label": "earnings",
"start_date_for_period": "2017-01-01",
"end_date_for_period": "2017-09-30",
"currency_/_unit": "USD",
"value": -866000.0
},
{
"label": "earnings",
"start_date_for_period": "2016-01-01",
"end_date_for_period": "2016-12-31",
"currency_/_unit": "USD",
"value": -1260000.0
}
]
}
]"""


def doc_to_text(doc) -> str:
    return f"{SYSTEM_PROMPT}\n\nText: {doc['text']}\n"


def doc_to_target(doc) -> str:
    """Gold entities as the JSON the prompt asks for (logged for inspection only)."""
    ents = [
        {
            "label": e["label"],
            "start_date_for_period": e["start_date_for_period"],
            "end_date_for_period": e["end_date_for_period"],
            "currency_/_unit": e["currency_/_unit"],
            "value": e["value"],
        }
        for e in doc["entities"]
    ]
    return json.dumps([{"entities": ents}])


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_DECODER = json.JSONDecoder()


def _strip_reasoning(text: str) -> str:
    text = _THINK_RE.sub("", text or "")
    # Unterminated thinking block (hit max_gen_toks mid-thought): nothing usable.
    if re.search(r"<think>", text, re.IGNORECASE):
        text = re.split(r"<think>", text, flags=re.IGNORECASE)[0]
    return text.strip()


def _entities_from_obj(obj):
    """Accept [{"entities": [...]}], {"entities": [...]}, or a bare entity list."""
    if isinstance(obj, dict):
        if isinstance(obj.get("entities"), list):
            return [e for e in obj["entities"] if isinstance(e, dict)]
        if "label" in obj or "value" in obj:
            return [obj]
        return None
    if isinstance(obj, list):
        out = []
        for item in obj:
            if isinstance(item, dict) and isinstance(item.get("entities"), list):
                out.extend(e for e in item["entities"] if isinstance(e, dict))
            elif isinstance(item, dict) and ("label" in item or "value" in item):
                out.append(item)
        return out  # [] is a valid "nothing found" answer
    return None


def _json_candidates(text: str):
    """Yield parsed JSON values: fenced blocks first, then every '[' / '{' start."""
    for block in _FENCE_RE.findall(text):
        try:
            yield json.loads(block.strip())
        except json.JSONDecodeError:
            pass
    i, n = 0, len(text)
    while i < n:
        if text[i] in "[{":
            try:
                obj, end = _DECODER.raw_decode(text, i)
                yield obj
                i = end  # skip nested starts inside a parsed value
                continue
            except json.JSONDecodeError:
                pass
        i += 1


def parse_entities(response: str):
    """Return (list_of_entity_dicts, valid_flag). Invalid -> ([], False)."""
    text = _strip_reasoning(response)
    if not text:
        return [], False
    # Unicode minus / fancy quotes sometimes break JSON.
    text = text.replace("−", "-").replace("“", '"').replace("”", '"')
    best = None
    for obj in _json_candidates(text):
        ents = _entities_from_obj(obj)
        if ents is None:
            continue
        # Prefer the candidate with the most entities (outermost full answer).
        if best is None or len(ents) > len(best):
            best = ents
    if best is None:
        return [], False
    return best, True


# ---------------------------------------------------------------------------
# Field normalisation
# ---------------------------------------------------------------------------

_NULLS = {"", "none", "null", "n/a", "na", "nan", "not available", "unknown"}
_DATE_RE = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")


def _is_null(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return isinstance(v, str) and v.strip().lower() in _NULLS


def norm_label(v):
    if _is_null(v):
        return None
    s = str(v).strip().lower().replace("_", "-").replace(" ", "-")
    if s in {"xbrl-oos", "oos", "xbrloos", "out-of-scope"}:
        return "XBRL-OOS"
    if s in {"revenue", "revenues"}:
        return "revenues"
    return s


def norm_date(v):
    if _is_null(v):
        return None
    s = str(v).strip()
    m = _DATE_RE.search(s)
    if m:
        y, mo, d = m.groups()
        return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"
    return s.lower()


def norm_unit(v):
    if _is_null(v):
        return None
    s = str(v).strip().lower()
    return {"$": "usd", "us$": "usd", "usd$": "usd", "share": "shares"}.get(s, s)


def norm_value(v):
    """Float rounded to 6 significant digits (hashable); unparseable -> raw string."""
    if _is_null(v):
        return None
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        x = float(v)
    else:
        s = str(v).strip().replace(",", "").replace("$", "").replace("−", "-")
        neg = s.startswith("(") and s.endswith(")")
        s = s.strip("()").strip()
        try:
            x = float(s)
        except ValueError:
            return s.lower()
        if neg:
            x = -abs(x)
    if math.isnan(x) or math.isinf(x):
        return None
    return float(f"{x:.6g}")


def _get(e, *keys):
    for k in keys:
        if k in e:
            return e[k]
    return None


def norm_entity(e):
    return (
        norm_label(_get(e, "label")),
        norm_date(_get(e, "start_date_for_period", "start_date")),
        norm_date(_get(e, "end_date_for_period", "end_date")),
        norm_unit(_get(e, "currency_/_unit", "currency/unit", "currency_unit", "currency", "unit")),
        norm_value(_get(e, "value")),
    )


# Tuple layout: (label, start, end, unit, value)
_PROJECTIONS = {
    "entity": (0, 1, 2, 3, 4),   # paper's full-entity match
    "no_value": (0, 1, 2, 3),    # everything except the value
    "no_period": (0, 3, 4),      # everything except the two dates
    "value": (4,),               # numeric normalisation only
    "period": (1, 2),            # temporal grounding only
    "unit": (3,),
    "label": (0,),
}


def _multiset_counts(gold, pred):
    g, p = Counter(gold), Counter(pred)
    tp = sum((g & p).values())
    return tp, sum(p.values()) - tp, sum(g.values()) - tp


# ---------------------------------------------------------------------------
# Per-doc results
# ---------------------------------------------------------------------------

def process_results(doc, results):
    pred_raw, valid = parse_entities(results[0])
    gold = [norm_entity(e) for e in doc["entities"]]
    pred = [norm_entity(e) for e in pred_raw]

    out = {"invalid_rate": float(not valid)}

    # Full-entity counts (paper headline), shared by several metrics.
    ent = _multiset_counts(gold, pred)
    for m in ("entity_f1", "entity_precision", "entity_recall", "entity_jaccard"):
        out[m] = ent

    # Relaxed / single-field F1s (diagnostics: which skill fails).
    for name, idx in _PROJECTIONS.items():
        if name == "entity":
            continue
        proj = lambda ts: [tuple(t[i] for i in idx) for t in ts]
        out[f"{name}_f1"] = _multiset_counts(proj(gold), proj(pred))

    # KPI-only full-entity F1: drop XBRL-OOS on both sides.
    out["kpi_entity_f1"] = _multiset_counts(
        [t for t in gold if t[0] != "XBRL-OOS"], [t for t in pred if t[0] != "XBRL-OOS"]
    )

    # Per-label full-entity counts and label-only counts (for macro-F1).
    per_label_entity, per_label_label = {}, {}
    gl, pl = Counter(t[0] for t in gold), Counter(t[0] for t in pred)
    for lab in set(gl) | set(pl):
        per_label_entity[lab] = _multiset_counts(
            [t for t in gold if t[0] == lab], [t for t in pred if t[0] == lab]
        )
        tp = min(gl[lab], pl[lab])
        per_label_label[lab] = (tp, pl[lab] - tp, gl[lab] - tp)
    out["label_macro_f1"] = per_label_label
    for lab in LABELS:
        out[f"entity_f1_{_metric_suffix(lab)}"] = per_label_entity.get(lab, (0, 0, 0))
    return out


def _metric_suffix(label):
    return "oos" if label == "XBRL-OOS" else label


# ---------------------------------------------------------------------------
# Aggregations
# ---------------------------------------------------------------------------

def _sum(items):
    tp = sum(i[0] for i in items)
    fp = sum(i[1] for i in items)
    fn = sum(i[2] for i in items)
    return tp, fp, fn


def _f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def micro_f1(items):
    return _f1(*_sum(items))


def micro_precision(items):
    tp, fp, _ = _sum(items)
    return tp / (tp + fp) if tp + fp else 0.0


def micro_recall(items):
    tp, _, fn = _sum(items)
    return tp / (tp + fn) if tp + fn else 0.0


def micro_jaccard(items):
    tp, fp, fn = _sum(items)
    return tp / (tp + fp + fn) if tp + fp + fn else 0.0


def label_macro_f1(items):
    """Appendix A: macro over labels present in gold; predicted-only labels excluded."""
    tot = {}
    for d in items:
        for lab, (tp, fp, fn) in d.items():
            a = tot.setdefault(lab, [0, 0, 0])
            a[0] += tp
            a[1] += fp
            a[2] += fn
    gold_labels = [lab for lab, (tp, _, fn) in tot.items() if tp + fn > 0]
    if not gold_labels:
        return 0.0
    return sum(_f1(*tot[lab]) for lab in gold_labels) / len(gold_labels)
