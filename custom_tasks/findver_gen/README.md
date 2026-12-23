# findver_gen

Generative lm-evaluation-harness tasks for **FinDVer**, from Zhao et al., EMNLP 2024, *FinDVer: Explainable Claim Verification over Long and Hybrid-Content Financial Documents* ([arXiv 2411.05764](https://arxiv.org/abs/2411.05764), [repo](https://github.com/yilunzhao/FinDVer), MIT license).

## Task

The model gets a financial document (from a 10-K or 10-Q) and a statement, and must decide whether the statement is **entailed** or **refuted**.

- There are only two labels, with no "not enough info" label, so chance is 50%. Labels are 50/50 in every skill.
- The task is generative: the model writes an answer, and the label is parsed from it.
- Only the final label is scored. The reasoning is not scored.

## Layout

```
findver_gen/
├── README.md                 # this file
├── utils.py                  # context building, prompts, answer parser, metrics
├── prepare_data.py, data/    # cleaned test.jsonl / testmini.jsonl
├── _base.yaml                # dataset loading, metrics, scoring
├── _cot.yaml  _do.yaml       # prompt style + generation settings
├── _oracle.yaml  _rag.yaml  _longctx.yaml   # setting (what goes in the context)
├── test/                     # 1,700 claims, for reporting
│   ├── cot/  oracle.yaml  rag.yaml  longctx.yaml
│   └── do/   oracle.yaml  rag.yaml  longctx.yaml
└── testmini_dev/             # 700 claims, for development and iteration
    ├── cot/  oracle.yaml  rag.yaml  longctx.yaml
    └── do/   oracle.yaml  rag.yaml  longctx.yaml
```

Each task file holds only `include:` lines (its prompt and setting templates), the task name, tags and the data file. All code and shared settings live in the main folder.

**testmini and test are disjoint:** none of the 700 testmini claims appears in test, and the example ids differ (`*-val-*` vs `*-test-*`). The two splits do share 155 filings, with different claims about them.

## Task variations (12 tasks)

`findver_{setting}_{prompt}[_testmini]`. The file `test/cot/rag.yaml` defines `findver_rag_cot`, and `testmini_dev/do/oracle.yaml` defines `findver_oracle_do_testmini`.

| Setting | What goes under "Financial Document:" | Input size (testmini, cl100k) |
|---|---|---|
| `oracle` | Only the annotated gold evidence paragraphs | median ~0.6K, max ~8K tokens |
| `rag` (**paper's main setting**) | Top-10 paragraphs from text-embedding-3-large, pre-computed by the authors | median ~2.2K, max ~11K |
| `longctx` | The whole filing | median ~51K, **max ~82K** |

| Prompt | Model output | `max_gen_toks` |
|---|---|---|
| `cot` (**paper's main prompt**) | Step-by-step reasoning ending in "Therefore, the statement is {entailed / refuted}." | 2048 |
| `do` | The label only | 256 |

| Split | Size | Use |
|---|---|---|
| (no suffix) = `test` | 1,700 (IE 600 / MATH 600 / KNOW 500) | Reporting |
| `_testmini` | 700 (IE 250 / MATH 250 / KNOW 200) | Fast iteration; the paper's analysis tables use this split |

The paper's headline number is **`findver_rag_cot`**: Table 3, "Average" on test.

Tags follow the folders, so you can run a whole folder at once. Each task still gets its own row in the results table.

| Tag | Runs |
|---|---|
| `findver_test` / `findver_testmini_dev` | All 6 tasks in that split folder |
| `findver_test_cot`, `findver_test_do`, `findver_testmini_dev_cot`, `findver_testmini_dev_do` | The 3 settings in that prompt folder |
| `findver_gen_oracle`, `findver_gen_rag`, `findver_gen_longctx` | One setting: both prompts and both splits |

## Metrics (every task reports all of them)

| Metric | Meaning |
|---|---|
| **`acc`** | **Main metric.** Accuracy over all claims, which is the paper's "Average" column (size-weighted). Strict: a response with no readable label counts as wrong. |
| `acc_paper` | The same accuracy under the paper's rule, where a response with no readable label gets a random guess. We score that guess as its expected value, 0.5, so the result is deterministic. Use this to compare against the paper's tables. |
| `invalid_rate` | Share of responses with no readable label. If it is not about 0, `acc` and `acc_paper` will differ. |
| `acc_ie` / `acc_paper_ie` | **FDV-IE**: finding facts in text and tables |
| `acc_math` / `acc_paper_math` | **FDV-MATH**: calculating from the document's numbers |
| `acc_know` / `acc_paper_know` | **FDV-KNOW**: applying outside finance or regulatory knowledge |

Skills are a tag on each example (`subset` = `ie`, `numeric` or `knowledge`), not separate tasks. One run gives all the skill numbers.

## Prompt

The prompt is copied word for word from the repo's `utils/model_input_utils.py`, and checked against it byte for byte:
- the instructions (the repo's system text),
- `Financial Document:` followed by the context,
- `Statement to verify: …`,
- and finally "Let's think step by step…" (CoT) or "Directly output the entailment label…" (DO).

All of this goes in a **single user turn**. The repo does the same for models whose chat template has no system role.

We use this for every model because of an lm-eval behavior: when a chat template rejects the system role, lm-eval silently **drops** the system message, and the model would lose the instructions. For models that do support a system role, this is a small change from the paper's prompt.

## Answer parsing (`utils.parse_label`)

The paper uses GPT-4o-mini to extract labels. Here the parser is a deterministic regex, applied in this order:

1. Remove `<think>…</think>` blocks. If a thinking block was never closed, the response counts as invalid.
2. Look for the last "the statement/claim is {entailed|refuted}".
3. Otherwise, look for the last "Answer/Label: …".
4. Otherwise, look for the last "the statement is {true|correct|false|incorrect|…}".
5. Otherwise, use the last label word anywhere in the response.

A negating or hedging word in front flips or settles the label: "not entailed" and "partially entailed" count as refuted.

**Check against the authors' released RAG-CoT outputs.** Their outputs, run through our `acc_paper_*` metrics, compared with the paper's Table 3:

| Model | Split | IE | MATH | KNOW | Avg | Paper Table 3 (IE / MATH / KNOW / Avg) |
|---|---|---|---|---|---|---|
| GPT-4o | testmini | 78.0 | 74.0 | 73.5 | 75.3 | 78.0 / 74.0 / 73.5 / 75.3 (exact) |
| GPT-4o | test | 80.8 | 71.3 | 76.8 | 76.3 | 80.7 / 71.3 / 76.8 / 76.2 |
| Claude-3.5-Sonnet | testmini | 74.8 | 77.2 | 66.0 | 73.1 | 74.8 / 77.2 / 66.0 / 73.1 (exact) |
| Mistral-Large | test | 78.7 | 73.2 | 76.6 | 76.1 | 78.3 / 73.5 / 75.6 / 75.8 |
| Qwen2.5-72B | test | 76.5 | 71.2 | 76.3 | 74.6 | 77.2 / 71.0 / 77.0 / 74.9 |
| Llama-3.1-8B | test | 70.8 | 56.2 | 61.9 | 63.0 | 72.2 / 58.3 / 64.2 / 64.9 |

For strong models the two agree within about 1 point. Weak models score about 2 points lower here: about 25% of their outputs never state a label, and GPT-4o-mini reads more of those than the regex does.

## Paper reference numbers (CoT)

| Setting | Split | GPT-4o | Best open model | Small 7–8B models |
|---|---|---|---|---|
| rag | test | 76.2 | 75.8 (Mistral-Large) | 58–70 |
| rag | testmini | 75.3 | 75.7 (Qwen2.5-72B) | 58–72 |
| oracle | testmini | 83.0 | ~82–84 | n/a |
| longctx | testmini | 82.4 | n/a | 52–69 |
| Human expert | 60 claims | 93.3 | | |

For DO (testmini, from Table 5): GPT-4o scores 69.4 with RAG and 78.1 with long-context.

## Usage

```bash
conda activate lm-eval-harness
B=/lustre/scratch/users/mostafa.awad/investllm/phase2_benchmarks/benchmarks

# Paper headline (RAG + CoT, test split)
lm_eval --model vllm --model_args pretrained=<model>,max_model_len=16384 \
  --tasks findver_rag_cot --include_path $B --apply_chat_template \
  --log_samples --output_path <out>

# All CoT settings on the dev split (includes longctx, so needs a long max_model_len)
lm_eval ... --tasks findver_testmini_dev_cot

# All short-context variations on the dev split
lm_eval ... --tasks findver_oracle_cot_testmini,findver_oracle_do_testmini,findver_rag_cot_testmini,findver_rag_do_testmini

# Long-context (needs a 128K model)
lm_eval --model vllm --model_args pretrained=<model>,max_model_len=98304 --tasks findver_longctx_cot_testmini ...
```

- **Set `max_model_len` high enough.** For a too-long input, lm-eval cuts tokens from the **left**, which removes the instructions first; a "Truncating context" warning in the log means this happened.
  - `longctx`: at least about 90K, since inputs reach about 82K tokens plus up to 2K generated.
  - `rag`: 16K is enough.
- Decoding is greedy. The paper used temperature 1.0 and a 512-token cap, so expect differences of a point or so.
- Reasoning models: raise `max_gen_toks`, e.g. `--gen_kwargs max_gen_toks=8192`. A thinking block that never closes counts as invalid.
- Do not use `--limit`. The data is sorted by skill (IE first), so a limited run fills only `acc_ie`.
- **`--log_samples` with `longctx` writes about 730 MB per task on test** (about 310 MB on testmini), because every logged sample includes the full filing. Point `--output_path` at scratch, not home.

## Data files

- **Reports:** `utils.py` reads them from `investllm_datasets/ws1_findver/financial_reports/`.
- **Claims:** the tasks read `data/*.jsonl`, written by `prepare_data.py`.
  - These are cleaned copies of `test.json` and `testmini.json`.
  - The raw testmini file can't be loaded by HF `datasets` because its fields differ by skill (e.g. `explaination` [sic], and `execution_result` with mixed types).
  - Re-run `prepare_data.py` if the raw data changes.

## Caveats

- **Label noise is about 5%.** A human check found 94% of labels correct, so scores top out around 94. The gold explanations also contain errors: in `numeric-val-0`, step 2 contradicts steps 3–4.
- **The RAG setting is noisy.** All of a claim's gold evidence is retrieved for only 43% of testmini claims (68% of gold paragraphs on average). The model must still answer entailed or refuted, so part of the RAG score measures the retriever, not the model.
- **Contamination.** The filings are from January–April 2024. That was after the cutoffs of the models the paper tested, but probably not after those of current models. All test labels and explanations have been public on GitHub since July 2026.
- **Gold explanations are missing for some items.** Test FDV-MATH items have empty explanations. This doesn't affect scoring.

## Audited variant

| task | file | items | drop list |
|---|---|---|---|
| `findver_oracle_cot_audited` | `test/cot/findver_oracle_cot_audited.yaml` | 214 of 1700 dropped, 1486 kept | `test/cot/findver_oracle_cot.audit_drops.txt` |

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
lm_eval --include_path benchmarks --tasks findver_oracle_cot,findver_oracle_cot_audited ...   # original and audited in one run
lm_eval --include_path benchmarks --tasks investllm_phase2_audited ...        # every audited task
```

