# financial_crab_gen

Generative lm-evaluation-harness tasks for **Financial CRAB**, dev-eval v1. Dataset id `financial-crab-dev-eval-20261119-v1`, dated 2026-11-19. It adapts CRAB (Romanou et al., *CRAB: Assessing the Strength of Causal Relationships Between Real-world Events*, EMNLP 2023, [paper](https://arxiv.org/abs/2311.04284), [repo](https://github.com/agromanou/CRAB)) to 10 financial stories.

The data stays in its bundle: `investllm_datasets/financial_crab_dev_eval/`, with `cases/`, `questions/` and `references/`. The bundle README covers how the data was built.

> **References are provisional.** Gold labels are cases where two LLM annotators (Fable 5.1 and GPT-6 Astra) agreed. **0 are human-verified.** All 10 stories were used while the pipeline was being built, so this is a development set, not a held-out test.

## How it differs from the general-domain `crab` task

The harness's `lm_eval/tasks/crab` is the original CRAB: news events, human labels, two article snippets per item, scored by log-likelihood or by regex.

These tasks differ in four ways:
- Each prompt carries a whole financial story: every frozen source document plus the event inventory, about 6–13k tokens.
- The model must answer with a JSON object.
- Strength answers can include **U**, an abstain state.
- There's a 7-way relation-family schema.

There is no binary or score variant.

## Tasks

| Task | n | Model sees → answers | Headline |
|---|---:|---|---|
| `financial_crab_core_strength_gen` | 690 | Story + a proposed cause → effect pair → `{"relation_family": "...", "answer": "A\|B\|C\|D\|U"}` | `macro_f1` |
| `financial_crab_cause_selection_gen` | 29 | Story + an effect + 4 candidate causes → `{"answer": "A\|B\|C\|D"}` | `accuracy` |
| `financial_crab_all_pairs_gen` | 1,951 | Same as core, over every candidate pair. Diagnostic only, scored against each teacher separately | `fable_/astra_macro_f1_abcd` |
| `financial_crab_*_gen_nosys` | | Same as above, with the system prompt merged into the user turn | |

Tags: the two main tasks carry `investllm_phase2`. `all_pairs` and the `_nosys` variants carry `financial_crab_optional` instead, so `--tasks investllm_phase2` does not pull in 23M extra prompt tokens or duplicate runs.

Groups:
- `financial_crab_gen` = core_strength + cause_selection. The group has no aggregate score because the two tasks use different metrics.
- `financial_crab_gen_nosys` = the same two tasks, `_nosys` variant.

Strength grades: A = high [80,100], B = medium [50,80), C = low [20,50), D = none [0,20). **U** is used for `accounting_composition`, `disclosure_of` or `uncertain`. It is an abstention, not a fifth grade.

Core label distribution: **A=28, B=37, C=8, D=617**.

## Prompt: identical to the official runner

`utils.py` imports the bundle's own `scripts/common.py` from its file path.
- **System message:** `common.SYSTEM`, passed through `description: "{{system_prompt}}"`. `process_docs` adds the prompt to each doc.
- **User turn:** `common.messages(q)[1]`. It's a JSON object with the story, cutoff, documents, event inventory and the question.

Checked: for all 690 + 29 + 1,951 docs, the system and user messages equal what `scripts/run_eval.py` sends.

- Use `--apply_chat_template`. Without it, lm-eval glues the system text directly onto the JSON.
- Use `*_nosys` for models whose chat template has no system role (e.g. Gemma). With those templates, lm-eval otherwise **drops the system message with only a warning**. Also use `*_nosys` for base models run without a chat template.

## Metrics

**Matching `score.py`.** These were cross-checked on random predictions: all 18 compared values were identical.

- Answers are parsed with the bundle's strict `parse_answer`. `<think>…</think>` and code fences are stripped. What remains must be one JSON object with a valid `answer`. Strength answers also need a valid `relation_family`.
- An unclosed `<think>` counts as invalid.
- Official metrics are computed on **valid responses only**. Failures appear as lower `coverage`; they are not counted as reasoning errors.

| Metric | Task | Meaning |
|---|---|---|
| **`macro_f1`** | core | **Headline.** Macro-F1 over the fixed classes A–D, on valid responses. U predictions count as misses. Always-D baseline: **0.2360** |
| `agreement` | core | Accuracy against the provisional reference, on valid responses. Always-D baseline: **0.8942**, so this number alone is misleading |
| `f1_A` … `f1_D` | core | Per-grade F1. Only 8 items are C, so `f1_C` is noisy |
| `relation_family_agreement` | core | Share of valid responses whose `relation_family` matches the reference |
| `mean_case_agreement` | core | Agreement averaged over the 10 stories |
| `abstain_rate` | core, all_pairs | Share of valid answers that are U |
| **`accuracy`** | cause_sel | **Headline.** Correct choice letter, on valid responses. Chance is 0.25 |
| `coverage` | all | Share of responses that pass the strict parser |
| `fable_/astra_agreement_abcd`, `*_macro_f1_abcd` | all_pairs | Compared with each teacher, restricted to pairs where that teacher gave A–D |
| `fable_/astra_agreement_with_u` | all_pairs | Compared with each teacher across all states, including U |

**Added here, not in `score.py`:**

| Metric | Meaning |
|---|---|
| `macro_f1_all`, `agreement_all`, `accuracy_all` | Same as the official metric, but every item counts and invalid responses are wrong. Use these to compare models with different coverage |
| `causal_detection_f1` | Binary F1: "is there a causal link?" Positive = A/B/C, negative = D, and U counts as not positive |
| `lenient_macro_f1_all`, `lenient_accuracy_all`, `lenient_coverage` | Uses a lenient parser: the last `{...}` in the answer that has a valid `answer` key, with prose around it allowed. A large gap from the strict metrics means the model's output format is the problem |

Offline checks: gold answers as predictions give 1.0 on everything. Always-D on core gives 0.8942 / 0.2360, matching the bundle README. Always-A on cause_selection gives 0.2414.

## Usage

```bash
conda activate lm-eval-harness
lm_eval --model vllm \
  --model_args pretrained=<model>,max_model_len=32768 \
  --tasks financial_crab_gen \
  --include_path /lustre/scratch/users/mostafa.awad/investllm/phase2_benchmarks/benchmarks \
  --apply_chat_template --log_samples --output_path <out_dir>
```

- **Context length.** Chat-templated prompts are 6.2k–13.1k tokens (median about 11.8k, measured with the InvestLLM tokenizer). Generation is `until: []` (EOS only) with `max_gen_toks: 16384`, so use `max_model_len=32768` (16,384 generation + 13.1k worst-case prompt).
  - If it's smaller, lm-eval **left-truncates the prompt** and cuts away source documents without any error.
  - For a 16k-context model, use `--gen_kwargs max_gen_toks=2048`. Non-reasoning models only need a few hundred tokens.
- **Decoding.** The default is greedy (`temperature=0`). The bundle's reference settings are for its Horizon model: `temperature=1.0`, `top_p=0.95`, `max_tokens=32768`, `reasoning_effort=high`. To reproduce them:
  `--gen_kwargs do_sample=True,temperature=1.0,top_p=0.95,max_gen_toks=32768` with `max_model_len=49152`, `--seed 20261015`, and `--model_args ...,enable_thinking=...` or chat-template kwargs as your model needs.
- **Cost.** core is about 8M prompt tokens and all_pairs about 23M. Prefix caching helps (`enable_prefix_caching=True`), because every question in a story shares the same long prefix.
- **Smoke test:** `--model dummy --limit 5`.

## Caveats

- The references are LLM consensus. Both annotators can share the same mistake. A disagreement should be checked against the evidence before it is called a model error.
- `cause_selection` has only 29 items (8 stories; FedEx and Intel have none), so a single item is worth 3.4 points.
- `utils.py` reads the bundle by absolute path (`DATA_ROOT`). If the bundle moves, update that constant and the `data_files` paths in the YAMLs.
- Data sha256 (first 16 hex characters): `questions/core_strength.jsonl` `11d936caee42f337`, `cause_selection.jsonl` `e3d3dd74e2b9f339`, `all_pairs.jsonl` `4838f852bf5baf58`, `scripts/common.py` `af54849567807f5a`. Run `python3 -B scripts/verify_bundle.py` in the bundle to check them.
