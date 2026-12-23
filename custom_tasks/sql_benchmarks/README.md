# SQL Benchmarks

## Overview

Execution-based text-to-SQL evaluation. Every score comes from running the predicted SQL on a real
database engine and comparing its result set with the gold query's result; there is no LLM judge.

| Task | Questions | Engine | What it measures |
| --- | --- | --- | --- |
| `bird_dev_20240627` | 1534 | SQLite | BIRD dev (release 20240627), with evidence |
| `beaver_goldtables` | 7978 | MySQL 9.3 | BEAVER, gold tables given |
| `beaver_setting1` | 7978 | MySQL 9.3 | BEAVER, gold tables + column mapping + join keys |
| `beaver_setting2` | 7978 | MySQL 9.3 | BEAVER, setting 1 + domain knowledge + query decomposition |
| `sql_conversion` (group) | 6 × 500 | SQLite, MySQL 8.4, PostgreSQL 14 | rewriting a BIRD Mini-Dev gold query in another dialect |

`sql_conversion` contains `sql_conversion_<src>2<tgt>` for every ordered pair of
`sqlite`, `mysql` and `postgresql`.

The three steps are: prepare the data once (download scripts below), generate with lm-eval
(`--log_samples`), and score the samples file with `rescore.py`. BIRD also reports execution
accuracy inside lm-eval; BEAVER and conversion need database servers, so lm-eval only reports whether
SQL could be extracted and `rescore.py` computes execution accuracy.

## Data Sources

| Benchmark | Source | Revision / checksum |
| --- | --- | --- |
| BIRD dev | https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip | sha256 `cdd6d19faeb45a23970b98d3ef6c40a87987c95459c2cf12076897a60cf5a630` |
| BEAVER questions | https://huggingface.co/datasets/beaverbench/beaver-query (gated) | `3c8eb607ee2b7709ad4b1d53243e04af1b9eda4b` |
| BEAVER tables and MySQL dumps | https://huggingface.co/datasets/beaverbench/beaver-table (gated) | `86f2c4ec45990ac30677dfdfec9826f28171000a` |
| BEAVER one-shot examples, query structures | https://github.com/beaverbench/beaver | `5a6509f6252a65265d3f4e38522c75823d128a62` |
| Mini-Dev databases and dumps | https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip | sha256 `cc48ba16838204e4e214512030cb572eeb5f7bcdd999bae4b9b6ff12ec13b92f` |
| Mini-Dev gold SQL (3 dialects) | https://huggingface.co/datasets/birdsql/bird_mini_dev | `f65faf4ae3b638c1fa6df1d3370c8d92c8366301` |

Nothing is redistributed: the prepare scripts download these files into the data directory, which is
git-ignored. The BEAVER datasets are gated: accept their terms on Hugging Face and make a token with
access available through the usual locations (`huggingface-cli login`, `HF_TOKEN_PATH` or `HF_HOME`).

## Prompts and Metrics

| Task | Prompt | In-task metrics | Reference metric (`rescore.py`) |
| --- | --- | --- | --- |
| BIRD | official bird-bench/mini_dev prompt (`abd11b6d`): SQLite `CREATE TABLE` statements, question, evidence as "External Knowledge", official instruction | `ex` (lenient extraction, answer as generated), `ex_simple/moderate/challenging`, `sql_extracted`, `missing` | EX (`set(pred rows) == set(gold rows)`, 30 s for prediction + gold) with lenient extraction (headline) and the official stop strings |
| BEAVER | official `get_ete_prompts` (gold tables): per-question system prompt, one-shot example of the question's split, question | `sql_extracted` (official `<ans>` rule), `missing` | official `accuracy_excluding_empty` (questions with a non-empty gold result), plus per split and on the BEAVER-400 subset |
| conversion | source-dialect gold SQL + target DDL, answer in a ```sql block | `sql_extracted`, `missing` | strict EX (official executor, 30 s) and tolerant EX (numbers rounded to 4 decimals, strings stripped) per direction |

Prompts are re-implemented here and were checked byte for byte against the official code at the pinned
commits: 1534/1534 BIRD prompts, 7978/7978 BEAVER prompts per configuration, 3000/3000 conversion
prompts (identical to the prompts behind the reference numbers below).

BIRD's two extraction rules: the official client stops generation at `--`, `\n\n`, `;` or `#`, which
cannot be used during generation with a thinking model, so `official_stop` applies those cuts to the
answer after the reasoning; `lenient` (the headline) takes the last ```sql block if there is one,
starts at the first `SELECT`/`WITH` and cuts at the first `;`.

## Setup

All data goes to `$SQL_BENCHMARKS_DATA` (default: the shared InvestLLM copy,
`/lustre/scratch/shared-folders/investllm-project/data/benchmarks/sql_benchmarks`; see `sqlbench/paths.py`).
Set it to use another copy, and keep it set for generation and scoring.

```bash
export SQL_BENCHMARKS_DATA=/path/to/sql_benchmarks_data
T=lm_eval/tasks/sql_benchmarks
python $T/prepare_bird.py       # stdlib only; ~350 MB download
python $T/prepare_minidev.py    # needs huggingface_hub; ~800 MB download
python $T/prepare_beaver.py     # needs datasets, huggingface_hub, pandas==3.0.3, tabulate==0.10.0
```

`prepare_beaver.py` refuses other pandas/tabulate versions because the example tables in the prompt are
rendered with `DataFrame.to_markdown`, whose output changes between versions. `prepare_bird.py` and
`prepare_minidev.py` accept `--zip PATH` for an already-downloaded archive and `--download_only` for
hosts without internet access.

The BEAVER and conversion servers are built once from the prepared dumps (about 2 to 3 GB each):

```bash
bash $T/engines/build_datadir.sh beaver-mysql    # MySQL 9.3.0, databases dw, nova, neutron
bash $T/engines/build_datadir.sh minidev-mysql   # MySQL 8.4.11, database BIRD
bash $T/engines/build_datadir.sh minidev-pg      # PostgreSQL 14.24, database bird
```

These run the official server images with pyxis/enroot (`srun --container-image`, so call them from
inside a Slurm job) or with `RUNTIME=docker`. The docker path has not been tested.

## Running

Generate with thinking enabled and log the samples. The settings below are the ones the reference
numbers were produced with; change them and the numbers stop being comparable.

```bash
lm-eval --model vllm \
  --model_args '{"pretrained": "<model>", "enable_thinking": true, "think_end_token": "<regex>",
                 "log_completion_metadata": true, "max_model_len": <ctx>}' \
  --gen_kwargs temperature=1.0,top_p=0.95,max_gen_toks=<ctx> --seed 42 \
  --tasks bird_dev_20240627 --apply_chat_template --confirm_run_unsafe_code \
  --log_samples --output_path <results>
```

- `<ctx>` = min(131072, the model's `max_position_embeddings`). Do not set `max_gen_toks` in the task
  files; with `max_gen_toks = max_model_len` the harness keeps the whole prompt.
- `--confirm_run_unsafe_code` is required for BIRD, which executes model SQL (read-only, on immutable
  database files, in a separate process; write/DDL statements are not executed).
- Do not pass `--system_instruction`: BEAVER's system prompt is part of the benchmark.
- `invest-llm-eval`'s `eval.py` builds this command; the SQL tasks are registered there but only run
  when named in `--tasks`.
- BEAVER's one-shot example is an assistant turn. Chat templates that require a reasoning field on
  assistant turns (K2-Horizon and its fine-tunes) get an empty one (`reasoning_content=""`), which
  renders as an empty think block; this matches the reference BEAVER runs.

## Scoring

```bash
python $T/rescore.py bird --samples '<results>/<run>/samples_bird_dev_20240627_*.jsonl' --out <scores>/bird
bash $T/engines/with_engines.sh beaver-mysql -- \
  python $T/rescore.py beaver --samples '<results>/<run>/samples_beaver_goldtables_*.jsonl' --out <scores>/beaver_goldtables
bash $T/engines/with_engines.sh minidev-mysql,minidev-pg -- \
  python $T/rescore.py conversion --samples '<results>/<run>/samples_sql_conversion_*.jsonl' --out <scores>/conversion
```

- `with_engines.sh` unpacks the built data directories to node-local disk, starts read-only servers on
  unix sockets with the reference statement limits, and passes the sockets to `rescore.py`.
- Environments: BIRD scoring is stdlib only. BEAVER needs `pandas==2.2.3` and `mysql-connector-python`
  (the official comparison converts results with `DataFrame.astype(str)`; with pandas 3 its gold ceiling
  drops from 386/386 to 379/386 on BEAVER-400, so `rescore.py` refuses other versions). Conversion needs
  `pymysql` and `psycopg2`.
- SQLite databases are copied to node-local disk once per node before execution (on a network
  filesystem some gold queries exceed the 30 s limit) and kept in `<tempdir>/sqlbench-<uid>` for later
  runs; `SQL_BENCHMARKS_LOCAL_DIR` changes the location, `SQL_BENCHMARKS_LOCAL_COPY=0` turns copying off.
- Outputs: `summary.json` and `per_item.jsonl` in `--out`.

**Answers of models that skip thinking.** The harness passes only the text after the think-end tag to
the task, so a model that answers without thinking gets an empty answer and scores 0 in lm-eval.
`rescore.py` recovers those answers from the logged generation metadata (no think-end tag, normal stop,
no think-start marker in the output) and reports how many it recovered (`answer_source`).
`--no_recover` disables this. All reference numbers use it; Gemma-4-E4B, for example, scores 623/1534
without and 879/1534 with recovery on BIRD.

**Checkpoints without `generation_config.json`.** If the end-of-turn token is not registered as EOS,
its text and everything after it end up in the answer. Do not edit the checkpoint; score with
`--truncate_at '<end-of-turn text>'` (for K2-Horizon fine-tunes `'<|ifm|im_end|>'`).

## Checks before reporting

- Record counts: BIRD 1534, each BEAVER configuration 7978, conversion 6 × 500.
- Gold-as-prediction ceilings (`rescore.py <bench> --gold_as_pred`): BIRD 1532/1534 lenient and
  1517/1534 official_stop (two gold queries take longer than 30 s); conversion MySQL 500, PostgreSQL
  498 strict [499 tolerant], SQLite 498.
- Special-token leakage: grep the extracted SQL in `per_item.jsonl` for `<|`.
- Report `finish_reason=length` counts (those items score 0) and `answer_source` counts.
- With one sample at temperature 1.0, BEAVER differences of a few questions are noise.

## Reference Results

Thinking effort high, temperature 1.0, top_p 0.95, seed 42, one sample, bf16, vLLM.

| Model | BIRD dev EX (lenient) | BEAVER-400 gold / s1 / s2 (of 386) | Conversion strict [tolerant] of 3000 |
| --- | --- | --- | --- |
| Gemma-4-31B-it | 1001/1534 = 0.652542 | 43 / 65 / 99 | 2770 [2897] |
| Gemma-4-12B-it | 984/1534 = 0.641460 | 46 / 53 / 86 | 2813 [2881] |
| Gemma-4-E4B-it | 879/1534 = 0.573012 | 36 / 55 / 62 | 2629 [2776] |
| Gemma-4-E2B-it | 830/1534 = 0.541069 | 17 / 31 / 32 | 2598 [2729] |
| K2-Horizon-7B (`f846b1e6`) | 748/1534 = 0.487614 | 27 / 51 / 67 | 2685 [2718] |

BEAVER-400 is the official 100-question-per-split sample (seed 77) of the full set; `rescore.py beaver`
reports it separately (`beaver400` in `summary.json`), so full runs can be compared with this column.
Rescoring the original generations with `rescore.py` reproduces every BIRD and BEAVER-400 number above
question by question. Conversion matches question by question except for strict EX on PostgreSQL
targets, where a few floating-point aggregates differ in the last digits between identical scorings
(PostgreSQL's parallel aggregation order), so strict totals move by ±1; tolerant EX is unaffected.

## Contamination

- BIRD train and BIRD dev use disjoint databases. Spider train's `formula_1` database is identical to
  BIRD dev's `formula_1`; exclude it from Spider-based training data.
- The conversion set is BIRD Mini-Dev, a subset of BIRD dev.
- BEAVER has no exact question or SQL overlap with Spider or BIRD train/dev.

## Notes

- The `new_tasks` CI job (`tests/test_tasks.py`) downloads task data on a runner; these tasks read
  prepared local data, so that job cannot pass for them (as for `crab`). Unit tests:
  `tests/test_sql_benchmarks.py`.
- Licences: prompt strings are reproduced from the official BIRD (CC BY-SA 4.0) and BEAVER (no licence
  stated) code; no upstream code or data is included in this repository.

## References

- BIRD: https://arxiv.org/abs/2305.03111
- BEAVER: https://arxiv.org/abs/2409.02038
- BIRD Mini-Dev: https://github.com/bird-bench/mini_dev

## Audited variant

| task | file | items | drop list |
|---|---|---|---|
| `bird_dev_20240627_audited` | `bird/bird_dev_20240627_audited.yaml` | 447 of 1534 dropped, 1087 kept | `bird/bird_dev_20240627.audit_drops.txt` |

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
lm_eval --include_path benchmarks --tasks bird_dev_20240627,bird_dev_20240627_audited ...   # original and audited in one run
lm_eval --include_path benchmarks --tasks investllm_phase2_audited ...        # every audited task
```

