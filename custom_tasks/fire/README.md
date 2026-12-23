# fire

Generative lm-evaluation-harness tasks for **FIRE**, a financial dataset for joint named-entity recognition and relation extraction.

- Paper: Hamad et al., *FIRE: A Dataset for FInancial Relation Extraction*, Findings of NAACL 2024 ([ACL Anthology](https://aclanthology.org/2024.findings-naacl.230/))
- Code and data: [hmhamad/FIRE](https://github.com/hmhamad/FIRE), CC BY 4.0. Local copy at `investllm_datasets/fire/` (commit `5369a3b`), including the annotation guidelines PDF.

The authors' evaluation scores token positions, because their main models label token spans. LLMs are bad at counting tokens, so these tasks match entities and relations **as text**, as the repo already does for its generative baseline, REBEL.

## Tasks

| Task | n | The model gets | The model returns | Headline |
|---|---:|---|---|---|
| `fire` | 454 | One sentence | `{"entities": [{"text", "type"}], "relations": [{"head", "type", "tail"}]}`, where head and tail are entity texts | `re_strict_f1` |
| `fire_re_given_entities` | 454 | The sentence plus the gold entities as a numbered list `[i] text (type)` | `{"relations": [{"head": i, "type", "tail": j}]}` | `re_f1` |

- `fire` is the paper's task: joint extraction.
- `fire_re_given_entities` is not in the paper. Because the gold entities are given, it measures relation extraction on its own. Entity numbers are exact, so this task needs no text matching.
- `fire_zero_shot` and `fire_one_shot` are `fire` with 0 and 1 few-shot examples instead of 5. They inherit everything else from `fire.yaml` (data, scoring, metrics, generation), so the three show how much the examples help. The one-shot task uses the first dev example (SoftBank, 6 relation types).
- `--tasks financial_relation_extraction` (or `investllm_phase2`) runs `fire` and `fire_re_given_entities` only. The 0- and 1-shot variants have no tags, so run them by name: `--tasks fire_zero_shot fire_one_shot`.

The test split is 454 sentences with 2,251 entities and 1,213 relations. There are 13 entity types and 18 relation types.

## Prompt

The whole prompt is **one user message**: the instructions (items 1–3), then the few-shot examples (item 4), then the test sentence ending with `Answer:`. There is no system message and there are no assistant turns.

This is deliberate. lm-eval's own few-shot mechanism is not used (`num_fewshot: 0`): with `--apply_chat_template`, this harness turns on `fewshot_as_multiturn`, which sends each example as a user/assistant turn pair. Some chat templates reject that. K2-Horizon, for example, requires a thinking field on every assistant message. **Don't pass `--num_fewshot`** to these tasks.

1. **Entity types.** One-line definitions, condensed from the annotation guidelines (Section 2).
2. **Relation types.** The definitions from the paper's LLM prompt (Appendix C.1). Each one also lists the usual (head type → tail type) pairs, taken from the pairs that occur in the train split.
   - `fire_rules.json` in the repo is older: it lacks Actionto, Constituentof and ActionMerge, and 15% of gold relations break it.
   - The train-derived pairs cover all but 3 of the 1,213 test relations.
3. **Rules.** Copy entity text exactly. List a repeated mention once per mention. Refer to entities by their text (`fire`) or number (`fire_re_given_entities`).
4. **Few-shot examples: 5**, fixed sentences from the **dev split**, always in the same order and written into the user message. To change how many are used, pick the function in the task's `doc_to_text`: `utils.doc_to_text_joint_<k>shot` (or `utils.doc_to_text_given_<k>shot`), with k from 0 to 5 (0 is zero-shot). lm-eval's n-shot column always shows 0.

   | Order | Dev # | Sentence | Relation types it shows |
   |---|---|---|---|
   | 1 | 19 | SoftBank bought COMDEX from The Interface Group on 1 April 1995 for $ 800 million | ActionBuy, ActionSell, Actionto, Actionin, Value, Valuein |
   | 2 | 375 | In the year 2021, Apple sold a record 5.4 million iPhones in India | Valuein, Locatedin, Productof, Quantity |
   | 3 | 222 | Comcast Appointments Carolyne Hannon as Senior Vice President of Western New England Region | Designation, Employeeof, Constituentof |
   | 4 | 247 | Manchester City returns to profit after scoring 19 % boost to revenues | Propertyof, ValueChangeIncreaseby |
   | 5 | 262 | Bristol-Myers, Squibb Agree to Merge: $12-Billion Stock Swap Would Form 2nd-Largest Drug Firm | ActionMerge, Sector, Actionto, Value |

   - Together they show 16 of the 18 relation types; Subsidiaryof and ValueChangeDecreaseby are covered only by their definitions. The first example shows the most relation types, so using only 1 example (`doc_to_text_joint_1shot`) is still informative.
   - None of the five sentences appears in the test split.
   - The paper instead used one example, picked at random from train on each run.

Prompt length for `fire` is about 2.4k tokens with 5 examples and 1.6k with 0. `fire_re_given_entities` is about 1.7k with 5 examples.

The input sentence is the dataset tokens joined by spaces, as released (`80 %`, `Pegasus s`, `Twenty - First Century Fox`).

**Decoding:** greedy, `until: []` (stop only at EOS), `max_gen_toks: 16384`.

## Scoring

**Parsing.**
- `<think>…</think>` blocks are removed. A reply cut off inside `<think>` has no answer.
- The answer is the **last** JSON object in the reply that has the key `entities` or `relations`. Code fences and text around it are fine.
- If there's no such object, the sample counts as empty: every gold item is missed. `parse_rate` reports how often this happens.

**Text normalisation** (`fire`, applied to both prediction and gold):
1. Strip the text.
2. Drop **one leading "the", "a" or "an"**.
3. Lowercase.
4. Remove **all whitespace**.

So `"the prior year"` = `"prior year"`, `"$1.3 million"` = `"$ 1.3 million"`, and `"101%"` = `"101 %"`.

Nothing else is forgiven. A missing or extra word is a wrong entity, and there is no partial-overlap credit. The leading article is dropped because 305 of the 2,251 gold test entities come right after "the/a/an", which the gold span leaves out. Only 7 gold spans include one.

Entity and relation type names are matched case-insensitively.

**Matching.**
- **Entity key:** `(text, type)`.
- **Relation key:** `(head text, relation, tail text)`. For `re_strict`, the head and tail also carry their entity types, taken from the model's own entity list, as SpERT does.
  - A relation whose head or tail is missing from the entity list fails `re_strict`, but can still count for `re_f1`.
  - If the list gives one text more than one type, any of those types can match.
- **ActionMerge** is the dataset's only symmetric relation, so head and tail can come in either order.
- **Keys are counted, not de-duplicated.** If gold has the same entity twice (the same text and type, as separate mentions), the model must list it twice to get both. Each prediction matches at most one gold item.

**Aggregation.**
- Each sentence contributes tp / fp / fn counts.
- The counts are summed over the whole test set, then P, R and F1 are computed once (micro). Short sentences don't get the same weight as long ones, as they would if per-sentence F1 were averaged.
- Macro-F1 is the mean of per-type F1 over all 18 relation types (or 13 entity types), as in the authors' `re_score`.

### Differences from the paper's position-based scoring

Text matching cannot tell apart two mentions with the same text and type in one sentence. Predicting such a text twice gets credit for both, whichever copies the model meant. This affects:
- 3.7% of test entity mentions (84);
- 0.4% of test relations: 5 relations that become identical when compared as text.

The only other differences are the forgiven spaces and leading article.

## Metrics

### `fire`

| Metric | Meaning |
|---|---|
| `re_strict_f1` | **Headline**, the paper's "Relation F1": head text, head type, relation label, tail text and tail type all correct. Micro |
| `re_strict_precision`, `re_strict_recall` | Its precision and recall |
| `ner_f1` | The paper's "Entity F1": entity text and type correct. Micro |
| `ner_precision`, `ner_recall` | Its precision and recall |
| `re_f1` | Extra: relation F1 ignoring entity types (head text, relation, tail text) |
| `re_strict_macro_f1`, `ner_macro_f1` | Extra: mean F1 over the 18 relation / 13 entity types |
| `parse_rate` | Share of replies containing a parsable JSON answer |

### `fire_re_given_entities`

| Metric | Meaning |
|---|---|
| `re_f1` | **Headline**: (head number, relation, tail number) correct. Micro. Entity types are given, so this is also the strict score |
| `re_precision`, `re_recall` | Its precision and recall |
| `re_macro_f1` | Mean F1 over the 18 relation types |
| `parse_rate` | As above. An entity number not in the list counts as a false positive |

In the `--log_samples` output, each metric stores only what it needs for one sentence: `[tp, fp, fn]` for the F1 / precision / recall metrics, the counts per type for the types that occur in the sentence for the macro metrics, and 1/0 for `parse_rate`. The prompt is not copied into the logged `doc`; it is in `arguments`.

## Reference numbers

Paper Table 3, FIRE test, micro F1 (%), mean ± std over 3 runs. "Relation F1" is exact match (boundaries, entity types, label).

| Model | Setting | Entity F1 | Relation F1 |
|---|---|---:|---:|
| SpERT | fine-tuned | 84.63 | 67.41 |
| PL-Marker | fine-tuned | 83.78 | 67.01 |
| REBEL | fine-tuned | – | 68.25 |
| GPT-3.5 | fine-tuned | 81.48 | 57.50 |
| GPT-3.5 | few-shot | 56.68 | 16.50 |
| Llama 2-7b | few-shot | 20.24 | 9.32 |

The paper's few-shot prompt is different from this task's. It is 1-shot with random train examples, gives relation definitions only, and asks for `[head, tail, relation]` triplets with no entity types. Its scores are therefore a rough reference, not a like-for-like comparison.
