# dg_evidence_750_gen

Generative lm-evaluation-harness tasks for **DG-Evidence-750**, from Park, Kim, Choi and Zubiaga, FinNLP 2026, *Relevant Is Not Enough: Expert-Audited Decision-Grade Web Evidence for Financial Fact Verification* ([paper](https://aclanthology.org/2026.finnlp-1.32/), [data](https://github.com/dweebee/dg-evidence-750)).

## The data

There are 150 financial and economic claims, from the Fin-Fact training split. Each claim has **5 web passages** (55–230 words) published on or before the claim date, which gives **750 (claim, passage) pairs**. Each pair has one expert-audited label, judging **that passage on its own**:

| Label | Name in the task | Meaning | Pairs |
|---|---|---|---|
| 0 | `IRRELEVANT` | Not about the claim | 302 |
| 1 | `INSUFFICIENT` | On topic, but can't decide the claim alone (wrong period, metric, entity, …) | 298 |
| 2 | `SUPPORTS` | Decision-grade: alone, it shows the claim is true | 71 |
| 3 | `REFUTES` | Decision-grade: alone, it shows the claim is false | 79 |

Pools by claim:
- 77 claims have at least one decision-grade passage.
- 60 have only relevant-but-insufficient ones.
- 13 have only irrelevant ones.
- 10 claims have both a SUPPORTS and a REFUTES passage.

## Tasks

| Task | Items | Input | Model output |
|---|---|---|---|
| `dg_evidence_pair` | 750 | Claim, claim date, one passage with its source title, domain and date | `Answer: IRRELEVANT / INSUFFICIENT / SUPPORTS / REFUTES` |
| `dg_evidence_rank` | 150 | Claim, claim date, all 5 passages numbered 1–5 | `Answer: <1-5>`: the most decision-grade passage |

Run both with the tag `dg_evidence_750`.

- **The paper evaluates no LLMs.** It tests rerankers and fine-tuned encoders, so **both prompts are ours** (`utils.py`).
- The label definitions follow the paper's annotation guidelines: matching entity, metric, period, geography, currency and comparison; multi-part claims; forecasts vs actual outcomes; verdict wording alone is not evidence.
- The prompt shows what the annotators saw: claim, cutoff date, passage, and the source's title, domain and date.
- The model may reason first and must end with an `Answer:` line.
- Zero-shot, greedy decoding, `max_gen_toks` 1024. Prompts are about 550 tokens median (pair) and 1,400 (rank), so any 4K-context model works.

## Metrics

### `dg_evidence_pair`: one run, four views of the labels

| View | Metrics | Collapsing | Human reference (annotator agreement before audit, 250 pairs) |
|---|---|---|---|
| **4-class** (main) | **`macro_f1`**, `acc`, `kappa` | 0 / 1 / 2 / 3 | 74.0% agreement, κ .606 |
| 3-way FEVER | `fever3_macro_f1`, `fever3_acc` | 0, 1 → NOT ENOUGH INFO; 2 → SUPPORTS; 3 → REFUTES | none |
| Relevance, paper's R(y) | `rel_acc`, `rel_kappa`, `rel_f1` | 1–3 vs 0 | 87.6%, κ .738 |
| Decision-grade, paper's D(y) | `dg_acc`, `dg_kappa`, `dg_f1` | 2–3 vs 0–1 | 87.2%, κ .604 |
| Per label | `recall_irrelevant` (n=302), `recall_insufficient` (298), `recall_supports` (71), `recall_refutes` (79) | | |
| Parsing | `invalid_rate` | | |

- `kappa` is Cohen's κ between the model and the gold labels, computed the same way as the paper's annotator κ. That makes it the closest available comparison to a human score.
- **Don't read the `*_acc` metrics alone.** The classes are unbalanced, so a model that always answers `INSUFFICIENT` scores `dg_acc` = `fever3_acc` = 0.80, while its kappa is 0 and its `dg_f1` is 0. Use F1 and kappa.
- An output with no readable label counts as wrong in every metric.

### `dg_evidence_rank`: the paper's main metric

| Metric | Meaning | Paper reference (rerankers) |
|---|---|---|
| **`dg_p1`** | Is the chosen passage decision-grade (label 2/3)? Over all 150 claims. **The paper's primary metric.** | Best: BGE-Frozen 45.33; GTE-REL 28.67. **Ceiling 51.3**, since only 77 of 150 pools have one |
| `dg_p1_available` | The same, on the 77 claims that have a decision-grade passage (the paper's "recovery at k=1") | BGE-Frozen 88.3, BGE-DG 85.7, GTE-REL 55.8 |
| `rel_p1` | Is the chosen passage at least relevant (label 1–3)? | BGE2.5-Frozen 86.00 (ceiling 91.3) |
| `invalid_rate` | No readable passage number | |

## Baselines (computed on this data)

| Predictor | pair `macro_f1` | pair `kappa` | pair `dg_f1` | rank `dg_p1` | rank `dg_p1_available` | rank `rel_p1` |
|---|---|---|---|---|---|---|
| Oracle | 1.00 | 1.00 | 1.00 | 51.3 | 100.0 | 91.3 |
| Always `INSUFFICIENT` / always passage 1 | 0.14 | 0.00 | 0.00 | 21.3 | 41.6 | 60.7 |
| Random | 0.23 | ≈0 | 0.31 | 20.0 | 39.0 | 62.0 |

## Usage

```bash
conda activate lm-eval-harness
lm_eval --model vllm --model_args pretrained=<model>,max_model_len=8192 \
  --tasks dg_evidence_750 \
  --include_path /lustre/scratch/users/mostafa.awad/investllm/phase2_benchmarks/benchmarks \
  --apply_chat_template --log_samples --output_path <out>
```

- Instructions, claim and passages all go in one user turn (no system prompt), so chat templates without a system role work.
- Reasoning models: raise `max_gen_toks`, e.g. `--gen_kwargs max_gen_toks=8192`. A thinking block that never closes counts as invalid.
- The pair data is grouped by claim, so `--limit` gives a few complete claims, not a stratified sample. Use the full set for real numbers.

## Files

The `data/` paths below are in the shared folder, `/lustre/scratch/shared-folders/investllm-project/data/benchmarks/dg_evidence_750/`, not in this repo.

| File | Purpose |
|---|---|
| `dg_evidence_pair.yaml`, `dg_evidence_rank.yaml` | The two tasks |
| `utils.py` | Prompts, answer parsers, metrics (kappa and macro-F1 checked against sklearn) |
| `prepare_data.py` → `data/pairs.jsonl`, `data/pools.jsonl` | Builds the task files from the raw release |
| `data/raw/` | Untouched upstream `dg-evidence-750.jsonl` and its README. `SOURCE.txt` records the commit (`dc65e18`) and sha256 |

Passages keep the order of the raw file. Labels are spread evenly across positions 1–5, so position doesn't give away the answer.

## Caveats

- **There is no license.** The upstream repo has no LICENSE file, and the passages are excerpts from third-party sites (NYT, Washington Post, …). Use for internal evaluation only; don't redistribute or upload.
- **It's small.** Only 71 SUPPORTS and 79 REFUTES pairs, so one item is about 1.3–1.4 points of their recall. On `dg_p1` over 150 claims, one item is 0.7 points. Treat per-class gaps under about 10 points as noise.
- **The labels are moderately reliable.** Annotators agreed with κ .60 on decision-grade before the audit. The final labels are mostly one expert's judgment, and the 250 A2-only pairs had no second check. A model scoring near κ .6 is roughly at human level.
- **The claims are political economy, not company finance.** Most come from PolitiFact/Snopes-style fact-checks: taxes, wages, debt, the stock market.
- **Contamination.** The claims are public 2007–2023 fact-checks, and models may know the verdict. The prompt tells the model to judge only from the passage, but that can't be enforced.
- **Passages are cut-out windows.** Some start or end mid-sentence, and some have scrambled two-column PDF text.
- **Conflicting pools.** In the 10 claims with both SUPPORTS and REFUTES passages, the ranking task counts *either* as a hit, as the paper does.
