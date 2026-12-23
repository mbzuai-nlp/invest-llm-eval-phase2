# crab

Generative lm-evaluation-harness tasks for **CRAB**. They follow the paper and the authors' released evaluation code wherever either one specifies a setting.

- Paper: Romanou et al., *CRAB: Assessing the Strength of Causal Relationships Between Real-world Events*, EMNLP 2023 ([arXiv 2311.04284](https://arxiv.org/abs/2311.04284))
- Official code: [agromanou/CRAB](https://github.com/agromanou/CRAB) (`src/prompts.json`, `src/pairwise_causality.py`, `src/graded_causality.py`)
- Data: the authors' release, local copy at `investllm_datasets/ws2_crab/hf_data/` (byte-identical to the shared `data/benchmarks/crab/data/` copy)

The authors did not write an lm-eval task. The existing `lm_eval/tasks/crab` in the team harness is a separate adaptation, so its tasks change the prompts and report accuracy. These tasks keep the official prompts, decoding and metric, so they can be compared with the paper.

## The task

Crowd workers rated how strongly one news event caused another, from 0 to 100. Experts re-scored disputed pairs. The model sees the news excerpts for the events.

| Task | n | Model answers | Gold | Headline |
|---|---:|---|---|---|
| `crab_binary` | 2,730 | Did event 1 cause event 2? A single word: yes / no | yes when score ≥ 50 | `macro_f1` |
| `crab_multiclass` | 2,730 | Strength A/B/C/D in `<Answer>` tags | A 80–99, B 50–79, C 20–49, D 0–19 | `macro_f1` |
| `crab_score` | 2,730 | A 0–100 score in `<Answer>` tags, mapped to A/B/C/D at 80 / 50 / 20 | same 4 classes | `macro_f1` |
| `crab_mcq` | 3,600 | Which of 4 events most likely caused this one, letter in `<Answer>` tags | one letter | `macro_f1` |

`--tasks crab` runs all four.

## Source of each setting

| Setting | Value here | Source |
|---|---|---|
| Prompts | Read at import time from `src/prompts.json`: `pairwise_binary_w_context`, `pairwise_bins_4_w_context`, `pairwise_score_w_context`, `mcq_w_context`. Exact wording, including typos ("Event A and Event B" in the score prompt) | Code. All 12,790 prompts were checked against an independent rebuild from the official repo |
| Roles | `instructions` = system message, `question` = user message | Code (GPT-4 call). The paper doesn't say |
| Article text | Inserted raw. The released articles contain literal `\n` sequences, which reach the model unchanged | Code (`str.format` on the raw fields) |
| Shots | Zero-shot | Code (`"shot": ""`). The paper's prompts contain no examples |
| Max output | **256 tokens** | Code and paper (Sec. 5.1) |
| Temperature | 0.2, sampling | Code (GPT-4 call). The paper says 0.3, which is what the GPT-3 call uses |
| Stop sequences | None | Code |
| Metric | Macro-F1 for all four tasks | Paper (Table 2) |
| Binary gold | Causal when the human score ≥ 50 | Paper (Fig. 5: Table 2 uses threshold 50). The paper doesn't say ≥ or >. The ≥ here matches the gold `class` field |
| Score → class | ≥80 A, ≥50 B, ≥20 C, else D | Paper (Sec. 5.2: map the score to the four classes; bins 0–20 / 20–50 / 50–80 / 80–100) |
| In-doc / cross-doc | Pairwise: both events from the same article (360 pairs). MCQ: effect and correct cause from the same document (1,586 rows) | Paper (Sec. 3.4, Table 2 caption) |
| MCQ rows | All 3,600 rows as released, duplicates included | Data release |

### Not specified by the paper or code

These are the only choices made here:

- **Answer parsing.** The official prompts ask for the answer in `<Answer>…</Answer>` tags (multiclass, score, MCQ) or as a single word yes/no (binary), but neither the paper nor the code includes a parser. Answers are read from the last `<Answer>` tag, or for binary the reply must start with yes/no. Answers that don't follow the format count as wrong.
- **Reasoning.** `<think>` blocks are not handled by this task. The harness removes reasoning before scoring, so the parser only sees the final answer.

### Could not be reproduced

- **MCQ article order.** The official script orders the context articles by an internal cause index that the released data doesn't keep. Here they follow the A–D option order.
- **Pre / post January 2022 split** (Table 2). The data has no dates.

## Effect of the 256-token limit

The paper and code both use 256 tokens, which this task keeps. A reasoning model that thinks for longer than that is cut off and its answer counts as wrong. Watch `coverage`. To measure such a model's ability rather than reproduce the paper, raise the limit with `--gen_kwargs max_gen_toks=16384` and report the run as non-official.

## Metrics

| Metric | Meaning |
|---|---|
| `macro_f1` | **Headline** (paper Table 2). Macro-F1 over the task's classes (yes/no, or A–D). Unparsable answers count as wrong |
| `macro_f1_in_doc`, `macro_f1_cross_doc` | Paper's in-doc / cross-doc columns |
| `accuracy`, `coverage` | Extra: exact-match accuracy, and the share of answers that could be parsed |
| `f1_yes`/`f1_no`, `f1_A`…`f1_D` | Extra: per-class F1 |
| `lenient_macro_f1`, `lenient_coverage` | Extra diagnostic: also accepts `\boxed{…}`, "Answer: X", or a bare answer. Shows how much a model loses to formatting |
| `score_mae`, `score_pearson` | Extra, score task only: error and correlation between the model's 0–100 score and the human score, on parsed answers |
| `macro_f1_unique`, `accuracy_unique` | Extra, MCQ only. The released file has only 2,430 unique items among its 3,600 rows. These count each item once |

Only `macro_f1` and its in-doc / cross-doc split come from the paper.

## Reference numbers

Paper Table 2, macro-F1 on all pairs:

| Model | binary | multiclass | score | MCQ |
|---|---:|---:|---:|---:|
| GPT-4 | 73.9 | 45.6 | 54.7 | 53.8 |
| GPT-3 (text-davinci-003) | 57.2 | 35.0 | 25.8 | 59.7 |
| Flan-Alpaca-GPT4-XL | 60.1 | 11.0 | 21.6 | 39.9 |

Baselines computed on this data (macro-F1):

| Task | Always the majority class | Uniform random |
|---|---:|---:|
| binary | 0.343 (always yes) | ~0.50 |
| multiclass / score | 0.132 (always C) | ~0.25 |
| MCQ | 0.106 (always D) | ~0.25 |

Labels are noisy. The paper reports low agreement between annotators (Krippendorff's α ≈ 0.28 over all classes), so the 4-way tasks have a low ceiling.

## Run

```bash
conda activate lm-eval-harness
lm_eval --model vllm \
  --model_args "pretrained=<model>,dtype=bfloat16,max_model_len=32768" \
  --include_path /lustre/scratch/users/mostafa.awad/investllm/phase2_benchmarks/benchmarks/crab \
  --tasks crab \
  --apply_chat_template \
  --seed 42 \
  --log_samples --output_path <out_dir>
```

- `--apply_chat_template` is required, so the instructions go in a system message as in the official code.
- Because decoding samples at temperature 0.2, scores change slightly between seeds. Report the mean over several seeds when comparing models.
- Smoke test: `--model dummy --limit 6`.

## Files

- `_crab_base.yaml`: settings shared by all tasks (data format, system message, decoding).
- `crab_<task>.yaml`: the four tasks.
- `utils.py`: prompt building from `prompts.json`, answer parsing, and metrics.
