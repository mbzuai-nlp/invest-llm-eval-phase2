# hifi_kpi_lite_gen

Generative lm-evaluation-harness task for **HiFi-KPI-Lite**, from Aavang et al. (2026), *HiFi-KPI: A Dataset for Hierarchical KPI Extraction from Earnings Filings*, LREC 2026 ([paper](https://aclanthology.org/2026.lrec-1.30/), [code](https://github.com/aaunlp/HiFi-KPI), [data](https://huggingface.co/datasets/AAU-NLP/hifi-kpi-lite)).

## Task

The model reads one paragraph from an SEC 10-K or 10-Q. It returns a JSON list with one entry per tagged number, each with five fields:

| Field | Example | What it tests |
|---|---|---|
| `label` | `earnings` | Classification into `revenues`, `earnings`, `eps`, `ebit`, or `XBRL-OOS` (any other tagged number) |
| `start_date_for_period`, `end_date_for_period` | `2023-01-01`, `2023-12-31` | Temporal grounding. "Year ended Dec 31, 2023" means Jan 1 to Dec 31. Point-in-time items have start = end. "…respectively" lists must be mapped in order. |
| `currency_/_unit` | `USD` | Unit. Mostly USD; also `shares`, `pure` (ratios), CAD, EUR. |
| `value` | `-217600000.0` | Numeric normalisation: scale words resolved, losses negative, percentages stored as fractions. |

- Prompt: the paper's Appendix B system prompt, which includes its own worked example, followed by `Text: <paragraph>`. The paper does not give the user-turn format, so `Text:` is an assumption based on that worked example. The prompt is transcribed from the PDF with the typographic characters (`−`, `∗∗`) restored to ASCII.
- Uses the **test split**: 856 paragraphs, 2,437 entities, filed 2023-11 to 2024-06.
- Gold entity counts: revenues 1,018 · XBRL-OOS 638 · earnings 509 · eps 173 · ebit 99.
- Data: `investllm_datasets/hifi_kpi_lite/data/*.parquet`, HF revision `e5d3185e`, CC BY 4.0.
  test sha256 `5c51ac99…`.

## Metrics

| Metric | Meaning |
|---|---|
| **`entity_f1`** / `entity_precision` / `entity_recall` / `entity_jaccard` | **The paper's headline (Table 5).** A predicted entity counts only if all 5 fields match a gold entity. Matching is a multiset per paragraph; counts are pooled over the split (micro). Jaccard = TP/(TP+FP+FN), which reproduces the paper's F1↔Jaccard pairs. |
| **`label_macro_f1`** | **The paper's label-extraction score (Table 5, App. A).** Only labels are compared, as a multiset per paragraph. Macro over the 5 gold labels; labels that appear only in predictions are excluded. |
| `label_f1`, `value_f1`, `period_f1`, `unit_f1` | Micro-F1 on a single field (or the start+end pair): **one skill at a time**. |
| `no_value_f1`, `no_period_f1` | Full match with values ignored, or with dates ignored. The gap to `entity_f1` shows how much each field costs. |
| `kpi_entity_f1` | `entity_f1` with XBRL-OOS dropped from both sides: the 4 KPIs that matter. |
| `entity_f1_{revenues,earnings,eps,ebit,oos}` | Full-entity F1 per label. |
| `invalid_rate` | Share of responses with no parseable JSON. These count as zero predictions. |

Reference numbers from the paper. The paper doesn't say which Lite split it used; Table 2 gives sizes that don't match the released files.

| Model | entity F1 | P | R | Jaccard | label Macro-F1 |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 0.440 | .448 | .433 | .282 | .543 |
| DeepSeek-V3.1 | 0.436 | .463 | .413 | .279 | .464 |
| Mistral-Small-3.2-24B | 0.422 | .423 | .422 | .268 | .470 |
| Gemma-3-27B-it | 0.356 | .358 | .355 | .217 | .543 |
| Fine-tuned BERT (sequence labelling) | – | – | – | – | 0.914 |

## Parsing and normalisation (`utils.py`)

The paper publishes no scorer, so these choices are ours:

1. Strip `<think>…</think>`. If a thinking block is never closed, the response is invalid.
2. Read fenced `json` blocks first, then every top-level JSON value. Keep the candidate with the most entities. Accepted shapes: `[{"entities": [...]}]`, `{"entities": [...]}`, or a bare list of entities. `[]` is a valid empty answer.
3. Field normalisation:
   - label: lower-cased; `oos` and `xbrl_oos` map to `XBRL-OOS`.
   - dates: any `YYYY-MM-DD`, `YYYY/MM/DD` or ISO-timestamp form becomes `YYYY-MM-DD`.
   - unit: case-insensitive; `$` maps to `usd`.
   - null-like values (`""`, `null`, `N/A`) are treated as equal.
   - value: numeric strings are accepted, with commas, `$`, parentheses-as-negative and the Unicode minus handled. Values are compared at **6 significant digits**, which is effectively exact.
4. No scale or sign tolerance: `-217.6` ≠ `-217600000`, matching the paper's "fully identical" rule.

Offline checks on the test split: gold as prediction gives 1.0 on every metric. Values ×1000 gives `entity_f1` 0.02 while `no_value_f1` stays 1.0. Start date set to the end date gives `period_f1` 0.096, the share of point-in-time entities. Fenced JSON, `<think>` blocks and string values all parse.

## Usage

```bash
conda activate lm-eval-harness
lm_eval --model vllm --model_args pretrained=<model>,max_model_len=16384 \
  --tasks hifi_kpi_lite_gen \
  --include_path /lustre/scratch/users/mostafa.awad/investllm/phase2_benchmarks/benchmarks \
  --apply_chat_template --log_samples --output_path <out_dir>
```

- The prompt is about 900 tokens and the longest test paragraph about 500. Answers run up to about 1K tokens without reasoning.
- Generation is `until: []` (stop at EOS) with `max_gen_toks: 8192`, so `max_model_len` must be at least about 10K. For non-reasoning models, `--gen_kwargs max_gen_toks=2048` is enough.
- The whole prompt goes in the user turn. To put the instructions in a real system message instead, the code would need a change (e.g. `--system_instruction` plus a doc_to_text that only sends `Text: …`).

## Known caveats (checked on the data)

- **About 11% of gold values cannot be recovered from the paragraph.** 263 of 2,437 test entities are reported "in thousands" with no cue in the text (e.g. "$14,165" → 14,165,000); the scale sits in a table header outside the paragraph. This caps `entity_f1` and `value_f1` below 1.0.
- **`eps` is broad.** The expert mapping sends EPS-*calculation* tags to `eps`: participating-share earnings, preferred dividends, dilutive share counts (e.g. AmEx "earnings allocated to participating share awards of $18 million" → `eps`).
- **Label noise comes from companies' own XBRL tags.** Tags were never audited. For example, an accounts-receivable "$0" is tagged `revenues`. 5 duplicated test paragraphs have conflicting gold.
- **Gold can contain duplicate entities.** Matching is a multiset, so a duplicate must be predicted twice.
- 41 test paragraphs start mid-sentence (scraping artifacts).
- Valid and test share 52 filings. Train and test share no filings, but 382 of the 514 test companies also appear in train.
- **Contamination:** the filings are public EDGAR documents, and the dataset has been public on HF since Feb 2025.

## Audited variant

| task | file | items | drop list |
|---|---|---|---|
| `hifi_kpi_lite_gen_audited` | `hifi_kpi_lite_gen_audited.yaml` | 332 of 856 dropped, 524 kept | `hifi_kpi_lite_gen.audit_drops.txt` |

The same task without the items the benchmark audit (`data_audit/`, see `report.html`) did not find clean:
every item whose `final` label is not `clean` (significant, solvable, or excluded by the
pre-checks) is dropped. Clean items, and duplicates that inherit a clean verdict, are kept. The drop list is frozen: it names its source
audit file, the rule and the date, and changes only when regenerated on purpose (then bump
`metadata.version`). Each doc keeps `orig_doc_id`, its `doc_id` in the original task.

`audit_filter.py` in the same folder runs the original task's own `process_docs` first, then removes the
listed `doc_id`s. It is an identical copy in every folder that has an audited variant: copy any fix to
all of them (`find benchmarks -name audit_filter.py`). The audited tasks carry only the tag
`investllm_phase2_audited`, so `--tasks investllm_phase2` never runs them.

```bash
lm_eval --include_path benchmarks --tasks hifi_kpi_lite_gen,hifi_kpi_lite_gen_audited ...   # original and audited in one run
lm_eval --include_path benchmarks --tasks investllm_phase2_audited ...        # every audited task
```

