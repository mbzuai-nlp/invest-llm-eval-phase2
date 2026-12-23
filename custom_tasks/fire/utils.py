"""FIRE (lm-evaluation-harness, generative).

FIRE: Hamad et al., "FIRE: A Dataset for FInancial Relation Extraction",
Findings of NAACL 2024. https://aclanthology.org/2024.findings-naacl.230/
Data and code: https://github.com/hmhamad/FIRE (CC BY 4.0), local copy at
investllm_datasets/fire/ (commit 5369a3b).

Two tasks:
  * fire                     joint entity + relation extraction from the sentence
                             (the paper's task). Entities and relations are matched
                             as text, not token positions.
  * fire_re_given_entities   relation extraction when the gold entities are given
                             as a numbered list (not in the paper). Relations refer
                             to entity numbers, so matching is exact.

Text matching (fire): both prediction and gold are normalised by stripping, dropping
one leading "the "/"a "/"an ", lowercasing and removing all whitespace. Nothing else
is forgiven: a missing or extra word is a wrong entity. Repeated keys are counted
(multiset), so an entity mentioned twice in a sentence must be predicted twice.

Metrics are micro-F1 over the whole test set: process_results returns per-sentence
tp/fp/fn counts and the aggregations add them up before computing P/R/F1.
"""

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path("/lustre/scratch/shared-folders/investllm-project/data/benchmarks/fire/data")

with open(DATA_DIR / "fire_types.json") as _f:
    _TYPES = json.load(_f)
ENTITY_TYPES = list(_TYPES["entities"])
RELATION_TYPES = list(_TYPES["relations"])
SYMMETRIC = {r for r, v in _TYPES["relations"].items() if v["symmetric"]}  # {"ActionMerge"}
_CANON_ENT = {t.lower(): t for t in ENTITY_TYPES}
_CANON_REL = {t.lower(): t for t in RELATION_TYPES}

# ---------------------------------------------------------------------------
# Prompt material
# ---------------------------------------------------------------------------

# Condensed from the annotation guidelines, Section 2
# (investllm_datasets/fire/supplemental_resources/fire_annotation_guidelines.pdf).
ENTITY_DEFS = {
    "Action": "an activity or event that is a transaction or occurrence in the financial market, e.g. acquire, sell, buy, merger, IPO, spin off, launch, invest, takeover.",
    "BusinessUnit": "a distinct unit or department within a company (not a subsidiary), including facilities, stores, company assets and the employees of that unit, e.g. semiconductor division, marketing department, manufacturing plants.",
    "Company": "the official or unofficial name of a registered company or a brand, e.g. Apple Inc., Uber, Bank of America.",
    "Date": "a time period, explicit or implicit, past, present or future, e.g. June 2nd, 2010; quarter ended 2021; last week; prior year.",
    "Designation": "an official position in a company, a job description, or a role in a financial transaction, e.g. CEO, President, Board of Directors, analyst, customer, seller, stockholder, trustee.",
    "FinancialEntity": "something with a monetary, countable or quantifiable value in finance, e.g. stock, revenue, profit, stake, taxes, loss, assets, amount outstanding.",
    "GeopoliticalEntity": "a country or political region, also when used as an adjective, e.g. U.S., Japanese, China, European Union.",
    "Location": "a geographical location that is not a country or political region, e.g. California, Paris, an address, Americas, Europe.",
    "Money": "a monetary value in any currency, e.g. $76.3 million, $4 Bn, Rs 33.80 crore, 1.2 BTC.",
    "Person": "the name of an individual, e.g. Meg Whitman, Mr. Baker.",
    "Product": "a physical object or service made or provided by a company, e.g. iPhone, cloud services, laptops, medical equipment.",
    "Quantity": "a numeric value that is not Money, such as a percentage, count or measurement, including its unit, e.g. 15 %, 25,000 units, 100 tons.",
    "Sector": "an economic area where businesses compete, or an area stated as a business, segment or sector; also generic terms such as manufacturer or developer, e.g. Tech, Healthcare, Retail, Software startup.",
}

# Definitions from the paper's LLM prompt (Appendix C.1), near verbatim. Actionto,
# Constituentof and ActionMerge are worded as in that prompt.
RELATION_DEFS = {
    "ActionBuy": "the purchase/acquisition of a Company, FinancialEntity, Product or BusinessUnit (tail) by a Company or a Person (head).",
    "Actionin": "the Date associated with an Action entity, i.e. when the action occurred.",
    "ActionMerge": "two companies or organizations enter into a merger agreement to form a single entity (symmetric).",
    "ActionSell": "the selling of a Company, FinancialEntity, Product or BusinessUnit (tail) by a Company or a Person (head).",
    "Actionto": "links an Action entity to the entity on which the action is taken.",
    "Constituentof": "one financial entity is part of another financial entity (also a BusinessUnit that is part of a Company or of another BusinessUnit).",
    "Designation": "the job title or position of a Person, or the Designation of a Company in the financial context.",
    "Employeeof": "a past, present or future employment relationship between a Person and a Company (or one of its business units).",
    "Locatedin": "the geographical location or country of an entity. Money and Quantity can be located where they were generated, lost, profited, etc. A Company is only located in a place if it is based there.",
    "Productof": "a Product is manufactured, sold, offered or marketed by a Company.",
    "Propertyof": "an umbrella relation for a general association between two entities, mainly ownership or part-of/composition, used when no more specific relation applies.",
    "Quantity": "the countable quantity of a FinancialEntity, BusinessUnit or Product.",
    "Sector": "the economic sector or industry a Company belongs to.",
    "Subsidiaryof": "a Company is a subsidiary (wholly or majority owned) of a parent Company; brands are subsidiaries of their parent Company.",
    "Value": "a non-countable value (monetary value or percentage) of a FinancialEntity, BusinessUnit or Product; a Company can have a Value only for monetary values such as net worth or sale price.",
    "ValueChangeDecreaseby": "the decrease in monetary value or quantity of a FinancialEntity (rarely: of a BusinessUnit quantity such as employees).",
    "ValueChangeIncreaseby": "the increase in value or quantity of a FinancialEntity (rarely: of a BusinessUnit quantity such as employees).",
    "Valuein": "the Date associated with a Money or Quantity entity, i.e. the time period the value refers to.",
}

# Allowed (head type -> tail types), ordered by frequency, from every pair that occurs
# in the FIRE train split. (supplemental_resources/fire_rules.json is older: it lacks
# Actionto, Constituentof and ActionMerge, and 15% of gold relations break it.)
RELATION_PAIRS = {
    "ActionBuy": [("Company", ["Company", "FinancialEntity", "BusinessUnit"]), ("Person", ["FinancialEntity", "Company"])],
    "Actionin": [("Action", ["Date"])],
    "ActionMerge": [("Company", ["Company"])],
    "ActionSell": [("Company", ["Company", "FinancialEntity", "BusinessUnit"]), ("Person", ["FinancialEntity", "Company"])],
    "Actionto": [("Action", ["Company", "FinancialEntity", "BusinessUnit"])],
    "Constituentof": [("FinancialEntity", ["FinancialEntity"]), ("BusinessUnit", ["Company", "BusinessUnit"])],
    "Designation": [("Person", ["Designation"]), ("Company", ["Designation"])],
    "Employeeof": [("Person", ["Company", "BusinessUnit"])],
    "Locatedin": [("Location", ["Location", "GeopoliticalEntity"]), ("BusinessUnit", ["Location", "GeopoliticalEntity"]),
                  ("Company", ["Location", "GeopoliticalEntity"]), ("Quantity", ["GeopoliticalEntity", "Location"]),
                  ("Money", ["Location"])],
    "Productof": [("Product", ["Company"])],
    "Propertyof": [("FinancialEntity", ["Company", "BusinessUnit", "Product", "Person"])],
    "Quantity": [("FinancialEntity", ["Quantity"]), ("BusinessUnit", ["Quantity"]), ("Product", ["Quantity"])],
    "Sector": [("Company", ["Sector"])],
    "Subsidiaryof": [("Company", ["Company"])],
    "Value": [("FinancialEntity", ["Money", "Quantity"]), ("Company", ["Money"])],
    "ValueChangeDecreaseby": [("FinancialEntity", ["Quantity", "Money"])],
    "ValueChangeIncreaseby": [("FinancialEntity", ["Money", "Quantity"])],
    "Valuein": [("Money", ["Date"]), ("Quantity", ["Date"])],
}
assert set(ENTITY_DEFS) == set(ENTITY_TYPES)
assert set(RELATION_DEFS) == set(RELATION_PAIRS) == set(RELATION_TYPES)

# Few-shot examples: fixed dev-split sentences, always in this order; the task YAML
# uses the first k (doc_to_text_joint_<k>shot / doc_to_text_given_<k>shot). Ordered so k=1 gets the example
# with the most relation types. Together the 5 show
# 16 of the 18 relation types (all but Subsidiaryof and ValueChangeDecreaseby).
FEWSHOT_DEV_IDS = [19, 375, 222, 247, 262]


def _sentence(tokens):
    return " ".join(tokens)


def _gold_entities(doc):
    t = doc["tokens"]
    return [(_sentence(t[e["start"]:e["end"]]), e["type"]) for e in doc["entities"]]


@lru_cache(maxsize=None)
def fewshot_samples():
    """The fixed dev examples, in order."""
    with open(DATA_DIR / "fire_dev.json") as f:
        dev = json.load(f)
    docs = tuple(dev[i] for i in FEWSHOT_DEV_IDS)
    assert _sentence(docs[0]["tokens"]).startswith("SoftBank bought COMDEX from The Interface Group")
    return docs


def _joint_answer(doc):
    ents = _gold_entities(doc)
    return json.dumps({
        "entities": [{"text": x, "type": y} for x, y in ents],
        "relations": [{"head": ents[r["head"]][0], "type": r["type"], "tail": ents[r["tail"]][0]}
                      for r in doc["relations"]],
    }, ensure_ascii=False)


def _entity_list(doc):
    return "\n".join(f"[{i}] {x} ({y})" for i, (x, y) in enumerate(_gold_entities(doc)))


def _given_answer(doc):
    return json.dumps({"relations": [{"head": r["head"], "type": r["type"], "tail": r["tail"]}
                                     for r in doc["relations"]]}, ensure_ascii=False)


def _relation_block():
    lines = []
    for r in RELATION_TYPES:
        pairs = "; ".join(f"{h} -> {' | '.join(ts)}" for h, ts in RELATION_PAIRS[r])
        lines.append(f"- {r}: {RELATION_DEFS[r]} [head -> tail: {pairs}]")
    return "\n".join(lines)


def _entity_block():
    return "\n".join(f"- {t}: {ENTITY_DEFS[t]}" for t in ENTITY_TYPES)


_JOINT_HEADER = """Extract the named entities and the relations between them from a sentence taken from financial news or company filings.

Entity types:
{entities}

Relation types. A relation goes from a head entity to a tail entity; the usual (head type -> tail type) pairs are given in brackets:
{relations}

Rules:
- Each entity text must be copied exactly from the sentence (a contiguous span of words).
- List every mention: if the same text is mentioned more than once as separate entities, list it once per mention.
- A relation refers to its head and tail by their entity text, exactly as written in your entity list.
- Only extract relations that the sentence states or clearly implies. A sentence can have no relations.

Answer with a single JSON object in this format:
{{"entities": [{{"text": "...", "type": "..."}}], "relations": [{{"head": "...", "type": "...", "tail": "..."}}]}}

"""

_GIVEN_HEADER = """Find the relations between the given entities in a sentence taken from financial news or company filings.

Relation types. A relation goes from a head entity to a tail entity; the usual (head type -> tail type) pairs are given in brackets:
{relations}

Rules:
- Use only the entities listed, referring to them by their number.
- Only extract relations that the sentence states or clearly implies. A sentence can have no relations.

Answer with a single JSON object in this format:
{{"relations": [{{"head": <entity number>, "type": "...", "tail": <entity number>}}]}}

"""


# The whole prompt is one user message: instructions, then the first k few-shot
# examples, then the test sentence. The task YAML picks k by choosing the function,
# e.g. `doc_to_text: !function utils.doc_to_text_joint_5shot`. lm-eval's own
# num_fewshot stays 0: with a chat template this harness would send its examples as
# separate user/assistant turns, which some chat templates reject (e.g. K2-Horizon
# requires a thinking field on assistant turns). Nothing is copied into the docs, so
# the logged samples stay small.
JOINT_INSTRUCTIONS = _JOINT_HEADER.format(entities=_entity_block(), relations=_relation_block())
GIVEN_INSTRUCTIONS = _GIVEN_HEADER.format(relations=_relation_block())


def _joint_query(doc):
    return f"Sentence: {_sentence(doc['tokens'])}\nAnswer:"


def _given_query(doc):
    return f"Sentence: {_sentence(doc['tokens'])}\nEntities:\n{_entity_list(doc)}\nAnswer:"


@lru_cache(maxsize=None)
def _joint_prefix(k):
    shots = "".join(f"{_joint_query(d)} {_joint_answer(d)}\n\n" for d in fewshot_samples()[:k])
    return JOINT_INSTRUCTIONS + shots


@lru_cache(maxsize=None)
def _given_prefix(k):
    shots = "".join(f"{_given_query(d)} {_given_answer(d)}\n\n" for d in fewshot_samples()[:k])
    return GIVEN_INSTRUCTIONS + shots


def _make_doc_to_text(prefix, query, k):
    def doc_to_text(doc):
        return prefix(k) + query(doc)
    return doc_to_text


for _k in range(len(FEWSHOT_DEV_IDS) + 1):
    globals()[f"doc_to_text_joint_{_k}shot"] = _make_doc_to_text(_joint_prefix, _joint_query, _k)
    globals()[f"doc_to_text_given_{_k}shot"] = _make_doc_to_text(_given_prefix, _given_query, _k)


def doc_to_target_joint(doc):
    return _joint_answer(doc)


def doc_to_target_given(doc):
    return _given_answer(doc)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def _strip_reasoning(text):
    text = _THINK.sub("", text or "")
    # An unterminated <think> (cut off at max_gen_toks) is all reasoning.
    return re.split(r"<think>", text, flags=re.I)[0]


def extract_json(response, keys):
    """The last JSON object in the response that has one of `keys`, else None."""
    text = _strip_reasoning(response)
    dec = json.JSONDecoder()
    found, pos = None, 0
    while True:
        start = text.find("{", pos)
        if start < 0:
            return found
        try:
            obj, end = dec.raw_decode(text, start)
        except ValueError:
            pos = start + 1
            continue
        if isinstance(obj, dict) and any(k in obj for k in keys):
            found = obj
        pos = end


def norm_text(s):
    s = re.sub(r"^(the|a|an)\s+", "", str(s).strip(), flags=re.I)
    return re.sub(r"\s+", "", s).lower()


def _canon(value, table):
    v = str(value).strip()
    return table.get(v.lower(), v)


def _list(obj, key):
    v = obj.get(key) if isinstance(obj, dict) else None
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def _rel_key(head, rtype, tail):
    if rtype in SYMMETRIC:
        head, tail = sorted([head, tail], key=repr)
    return (head, rtype, tail)


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------

def _counts(pred, gold):
    """[tp, fp, fn] for two Counters of keys (multiset match)."""
    tp = sum((pred & gold).values())
    return [tp, sum(pred.values()) - tp, sum(gold.values()) - tp]


def _by_type(pred, gold, type_of, types):
    out = {t: [0, 0, 0] for t in types}
    inter = pred & gold
    for k, n in pred.items():
        out.setdefault(type_of(k), [0, 0, 0])[1] += n - inter.get(k, 0)
    for k, n in gold.items():
        out.setdefault(type_of(k), [0, 0, 0])[2] += n - inter.get(k, 0)
    for k, n in inter.items():
        out[type_of(k)][0] += n
    return out


def score_joint(pred_obj, doc):
    gold_ents = _gold_entities(doc)
    g_ent = Counter((norm_text(x), y) for x, y in gold_ents)
    g_rel = Counter(_rel_key(norm_text(gold_ents[r["head"]][0]), r["type"], norm_text(gold_ents[r["tail"]][0]))
                    for r in doc["relations"])
    g_rel_t = Counter(_rel_key((norm_text(gold_ents[r["head"]][0]), gold_ents[r["head"]][1]), r["type"],
                               (norm_text(gold_ents[r["tail"]][0]), gold_ents[r["tail"]][1]))
                      for r in doc["relations"])

    p_ent, p_rel, p_rel_t = Counter(), Counter(), Counter()
    types_of_text = {}
    for e in _list(pred_obj, "entities"):
        txt = norm_text(e.get("text", ""))
        if not txt:
            continue
        typ = _canon(e.get("type", ""), _CANON_ENT)
        p_ent[(txt, typ)] += 1
        types_of_text.setdefault(txt, [])
        if typ not in types_of_text[txt]:
            types_of_text[txt].append(typ)
    left = Counter(g_rel_t)
    for r in _list(pred_obj, "relations"):
        h, t = norm_text(r.get("head", "")), norm_text(r.get("tail", ""))
        if not h or not t:
            continue
        rt = _canon(r.get("type", ""), _CANON_REL)
        p_rel[_rel_key(h, rt, t)] += 1
        # Entity types come from the model's own entity list. An entity missing
        # from the list has no type, so the relation fails the strict match. If the
        # list gives the text several types (e.g. "Mobile Products" BusinessUnit and
        # "mobile products" Product, equal after normalisation), any of them may match.
        cands = [_rel_key((h, ht), rt, (t, tt))
                 for ht in types_of_text.get(h, [None]) for tt in types_of_text.get(t, [None])]
        key = next((k for k in cands if left[k] > 0), cands[0])
        if left[key] > 0:
            left[key] -= 1
        p_rel_t[key] += 1

    return {
        "parsed": pred_obj is not None,
        "ner": _counts(p_ent, g_ent),
        "re": _counts(p_rel, g_rel),
        "re_strict": _counts(p_rel_t, g_rel_t),
        "ner_by_type": _by_type(p_ent, g_ent, lambda k: k[1], ENTITY_TYPES),
        "re_strict_by_type": _by_type(p_rel_t, g_rel_t, lambda k: k[1], RELATION_TYPES),
    }


def _as_index(v, n):
    if isinstance(v, bool):
        return None
    if isinstance(v, str) and re.fullmatch(r"\s*\[?\d+\]?\s*", v):
        v = int(v.strip().strip("[]"))
    return v if isinstance(v, int) and 0 <= v < n else None


def score_given(pred_obj, doc):
    n = len(doc["entities"])
    gold = Counter(_rel_key(r["head"], r["type"], r["tail"]) for r in doc["relations"])
    pred = Counter()
    for r in _list(pred_obj, "relations"):
        h, t = _as_index(r.get("head"), n), _as_index(r.get("tail"), n)
        if h is None or t is None:
            continue  # unknown entity number: cannot be right, counted as a false positive
        pred[_rel_key(h, _canon(r.get("type", ""), _CANON_REL), t)] += 1
    bad = sum(1 for r in _list(pred_obj, "relations")
              if _as_index(r.get("head"), n) is None or _as_index(r.get("tail"), n) is None)
    c = _counts(pred, gold)
    c[1] += bad
    return {
        "parsed": pred_obj is not None,
        "re": c,
        "re_by_type": _by_type(pred, gold, lambda k: k[1], RELATION_TYPES),
    }


# Each metric logs only what its aggregation needs: [tp, fp, fn], or the per-type
# counts of the types that occur in the sentence, or 1/0 for parse_rate.

def _nonzero(by_type):
    return {t: c for t, c in by_type.items() if any(c)}


def process_results_joint(doc, results):
    pred = extract_json(results[0] if results else "", ("entities", "relations"))
    rec = score_joint(pred, doc)
    out = {f"re_strict_{m}": rec["re_strict"] for m in ("f1", "precision", "recall")}
    out.update({f"ner_{m}": rec["ner"] for m in ("f1", "precision", "recall")})
    out["re_f1"] = rec["re"]
    out["re_strict_macro_f1"] = _nonzero(rec["re_strict_by_type"])
    out["ner_macro_f1"] = _nonzero(rec["ner_by_type"])
    out["parse_rate"] = int(rec["parsed"])
    return out


def process_results_given(doc, results):
    pred = extract_json(results[0] if results else "", ("relations",))
    rec = score_given(pred, doc)
    out = {f"re_{m}": rec["re"] for m in ("f1", "precision", "recall")}
    out["re_macro_f1"] = _nonzero(rec["re_by_type"])
    out["parse_rate"] = int(rec["parsed"])
    return out


# ---------------------------------------------------------------------------
# Aggregations (corpus-level micro / macro)
# ---------------------------------------------------------------------------

def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _micro(items):
    return _prf(*[sum(c[i] for c in items) for i in range(3)])


def _macro(items, types):
    # Mean F1 over all types of the dataset, as in the authors' re_score.
    tot = {t: [0, 0, 0] for t in types}
    for by_type in items:
        for t, c in by_type.items():
            if t in tot:
                for i in range(3):
                    tot[t][i] += c[i]
    return sum(_prf(*c)[2] for c in tot.values()) / len(types)


def agg_f1(items):
    return _micro(items)[2]


def agg_precision(items):
    return _micro(items)[0]


def agg_recall(items):
    return _micro(items)[1]


def agg_re_macro_f1(items):
    return _macro(items, RELATION_TYPES)


def agg_ner_macro_f1(items):
    return _macro(items, ENTITY_TYPES)


def agg_parse_rate(items):
    return sum(items) / len(items)
