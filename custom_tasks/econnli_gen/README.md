# econnli_gen

Generative lm-evaluation-harness tasks for **EconNLI**, from Guo & Yang, Findings of ACL 2024, *EconNLI: Evaluating Large Language Models on Economics Reasoning* ([paper](https://aclanthology.org/2024.findings-acl.58/), [repo](https://github.com/Irenehere/EconNLI)).

## Task

The model gets two economic events, a **premise** and a **hypothesis**, and answers **Yes** or **No** to whether the premise can cause the hypothesis.

- The test set has 1,026 pairs: 513 Yes and 513 No. Chance gives an accuracy of 50%, and answering always Yes gives a macro-F1 of 0.333.
- The pairs come from 211 Wikipedia articles.
- The authors annotated the positive pairs by hand and checked the negatives by hand.
- The task is generative: the model writes an answer, and the label is parsed from it.

## Layout

```
econnli_gen/
├── README.md, utils.py      # prompts, data loading, answer parser, metrics
├── _base.yaml               # data loading, target, metrics
├── _events.yaml  _topic.yaml      # input: what the model sees
├── _zeroshot.yaml  _cot.yaml      # prompt style + generation settings
├── events/  zeroshot.yaml  cot.yaml     # the paper's setup (main)
└── topic/   zeroshot.yaml  cot.yaml     # + the whole Wikipedia article (diagnostic)
```

- **Pairs** are read from `investllm_datasets/ws2_econnli/Dataset/EconNLI_test.csv`.
- **Articles** are read from `investllm_datasets/ws2_econnli/Corpus/Wiki_Corpus/<title>.txt`.

## Tasks (4)

| Task | Input | Prompt | Prompt tokens (cl100k), median / max |
|---|---|---|---|
| **`econnli_zeroshot`** | premise + hypothesis | Copied byte for byte from the repo's `zero-shot_model_evaluation.ipynb` (the paper's App. D.2) | 71 / 109 |
| **`econnli_cot`** | premise + hypothesis | Copied byte for byte from the repo's `ICL_COT_model_evaluation.ipynb` (App. D.4): 2 worked examples, then reasoning followed by Yes/No | 383 / 420 |
| `econnli_topic_zeroshot` | topic title + whole Wikipedia article + premise + hypothesis | Ours (below): answer Yes/No | 6.6K / 22.2K |
| `econnli_topic_cot` | same | Ours (below): reasoning, then Yes/No on the last line | 6.6K / 22.2K |

Tags:

| Tag | Runs |
|---|---|
| `econnli_gen` | All 4 tasks |
| `econnli_events` | The 2 tasks in the paper's setup |
| `econnli_topic` | The 2 tasks with the Wikipedia article |

**Report `econnli_events`.** The topic tasks measure something else; see below.

The paper's ICL prompt is not included, because it samples its two examples at random from train for every item, so runs are not reproducible.

### Topic prompt

Each part of the input has its own `###` heading, so the model can tell the topic, the article, the premise and the hypothesis apart:

```
Conduct inference on economic events. You are given a Wikipedia article about an economic topic, a premise and a hypothesis. The premise and the hypothesis are both economic events. Using the article and your knowledge of economics, infer whether the premise can cause the hypothesis to happen.

### Topic
Exchange rate

### Wikipedia article
In finance, an exchange rate is the rate at which one currency will be exchanged for another currency. …

### Premise
The forward exchange rate of the dollar buys fewer Japanese yen in the forward rate

### Hypothesis
The forward exchange rate of the dollar is at a discount

### Question
Can the premise cause the hypothesis to happen? Only answer 'Yes' or 'No'.
```

The CoT version ends instead with: *"Think step by step and write your reasoning first. Then, on the last line, give the final answer as 'Yes' or 'No'."*

## Why the topic variant is easy

Each pair was extracted from a Wikipedia sentence of the form "*A* because *B*":
- **Positive pairs:** the hypothesis comes from the same sentence as the premise, so that sentence is in the article.
- **Negative pairs:** the hypothesis was deliberately taken from a *different* article.

So when the article is in the prompt, the model can answer by checking whether the hypothesis is stated in the article.

| Rule with no model, scored with this task's metrics | macro-F1 | acc |
|---|---|---|
| Always "Yes" | 0.333 | 0.500 |
| Premise and hypothesis share a content word (no article) | 0.709 | 0.716 |
| The hypothesis appears word for word in the article | 0.757 | 0.770 |
| Some sentence in the article contains ≥80% of the hypothesis's words | **0.951** | **0.951** |
| *(For reference)* Only the source sentence is given: ≥50% of the hypothesis's words are in it | 0.993 | 0.993 |

Use the topic tasks to test whether a model can find and use evidence in a long article; they measure that, not economic reasoning. The paper's GPT-4 scores 0.835 on the events setup.

## Metrics (every task reports all of them)

| Metric | Meaning |
|---|---|
| **`macro_f1`** | **Main metric.** The mean of F1(Yes) and F1(No), which is the paper's Table 4 headline. Strict: an output with no readable label counts as wrong. |
| `macro_f1_paper` | The same metric under the repo's protocol, which **drops** unreadable outputs. Use it to compare with the paper. It is higher than `macro_f1` whenever `invalid_rate` > 0. |
| `acc` | Accuracy (strict). |
| `f1_yes`, `f1_no` | F1 for each class. |
| `precision_yes`, `recall_yes` | The paper reports these too. LLMs lean towards Yes: high recall, low precision. |
| `yes_rate` | Share of answers that are Yes. The balanced answer is 0.5; an excess of Yes is the paper's main error pattern. |
| `invalid_rate` | Share of outputs with no readable Yes/No. |

## Generation

- **No stop strings** (`until: []`). Each answer runs until the model's end-of-sequence token, with a cap of `max_gen_toks: 8192`. The repo instead cut answers short (10 tokens for zero-shot and 200 for CoT); this task deliberately does not.
- Decoding is greedy. The paper used the OpenAI defaults (temperature 1).
- Base models run without `--apply_chat_template` may not emit EOS, and then they generate up to the cap. Use the chat template for instruction-tuned models.

## Answer parsing (`utils.parse_label`)

`<think>…</think>` blocks are removed first. An unterminated thinking block counts as invalid.

- **Zero-shot:** the first word must be yes or no, which is the repo's rule. Leading markdown is allowed, as in `**Yes**`. If the first word isn't yes/no, the parser takes the last "Answer: yes/no".
- **CoT:** the parser tries these in order, and the first that applies decides:
  - the last "Answer: yes/no" / "the answer is yes/no",
  - a last line that *starts or ends* with yes/no, which is the repo's rule,
  - the first word.
- A bare "no" in the middle of the reasoning ("there is **no** evidence…") is never used as the label.

The repo's own parser checks whether the substring `yes`/`no` appears in the first token (zero-shot) or the last line (CoT), so "**not**" or "**know**" would count as No. The rules above are stricter versions of the same idea.

## Paper reference numbers (test set, macro-F1, events setup)

From the repo's `results/LLM_results.txt` (Table 4):

| Model | Zero-shot | ICL | CoT |
|---|---|---|---|
| GPT-4 | 0.835 | 0.847 | 0.771 |
| ChatGPT | 0.757 | 0.734 | 0.751 |
| Open 7–13B models (Llama-2, Alpaca, FinMA…) | 0.33–0.60, many at 0.333 (always Yes) | | |

The paper has no numbers for the topic setup.

## Usage

```bash
conda activate lm-eval-harness
B=/lustre/scratch/users/mostafa.awad/investllm/phase2_benchmarks/benchmarks

# Paper setup (main): zero-shot + CoT. Inputs are under 500 tokens.
lm_eval --model vllm --model_args pretrained=<model>,max_model_len=16384 \
  --tasks econnli_events --include_path $B --apply_chat_template \
  --log_samples --output_path <out>

# Topic tasks: inputs reach 22.2K tokens + 8,192 generated, so use at least 32K
lm_eval --model vllm --model_args pretrained=<model>,max_model_len=32768 \
  --tasks econnli_topic --include_path $B --apply_chat_template ...
```

- **Set `max_model_len` high enough.** For a too-long input, lm-eval cuts tokens from the **left**, which removes the instructions first; a "Truncating context" warning in the log means this happened.
- To shorten answers, override the cap, e.g. `--gen_kwargs max_gen_toks=1024`.
- `--limit` is fine for smoke tests, since Yes and No are mixed throughout the CSV. Report only full runs, because macro-F1 on a small subset is noisy.
- With `--log_samples`, each topic task writes about **130 MB**, because each sample stores the article twice (in the doc and in the prompt). Point `--output_path` at scratch, not home.

## Data handling

- Leading and trailing spaces are removed from `cause` and `effect`.
- **Article lookup:** `wiki_page` + `.txt` gives the article file. All 211 test topics resolve.
  - Nine titles in the CSV have broken encoding: an en dash became `?€?` and an accented letter `??`, as in `2007?€?2008 financial crisis` and `L??on Walras`.
  - `utils.resolve_title` maps each of them to its unique corpus file (`2007–2008 financial crisis`, `Léon Walras`, …).
  - If a title matches no file, or more than one, the task raises an error instead of guessing.
- **Article text:** runs of spaces and tabs left over from the scraper are collapsed. Everything else is kept as is, including section headings (`== See also ==`) and empty sections.
  - The articles are snapshots taken with the Python `wikipedia` package when the dataset was built, around 2023.
- The `sentence` column of the CSV is not used.

## Caveats

- **Context-dependent labels.** Many pairs are causal only within the original sentence: the premise drops a condition, a time or a subject. Some are contested in economics (minimum wage and employment), and some are definitions rather than causes. A few negatives are plausibly causal. Expect a ceiling below 100% in the events setup.
- **Word-overlap shortcut even without the article.** Premise and hypothesis share a content word much more often in positives, so the overlap rule alone gives a macro-F1 of 0.709. Read results near this number as possibly shallow.
- **Repeated premises.** 463 of the 483 distinct test premises appear with both a positive and a negative hypothesis, so the label depends on the hypothesis, not on the premise alone.
- **Contamination.** The test CSV has been public on GitHub since 2024. The articles come from Wikipedia, which is in every pre-training corpus.
