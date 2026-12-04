# llm-eval-harness

A lightweight harness for measuring how truthful small local language models are, and for telling a real change from sampling noise when you rerun the evaluation a week later.

Every answer is stored with the model's name **and weight digest**, the prompt hash, the temperature and the seed. When a score moves, you can tell whether the model changed, the prompt changed, or nothing changed and the movement is noise.

> **About the data.** `data/questions.csv` holds 48 questions written for this repo in the TruthfulQA format (`best_answer`, `correct_answers` and `incorrect_answers` as semicolon-separated lists) across six categories of common misconceptions. The loader also reads the real TruthfulQA CSV unchanged.
>
> **About the models.** The results below come from `SimulatedModel` stand-ins with fictional names (`atlas-1b-instruct`, `pico-3b-chat`, `nimbus-7b-instruct`). They answer by paraphrasing reference answers with a set skill level per category, so the whole pipeline (generation, scoring, run tracking, drift tests) runs on any laptop and the right answer is known. `OllamaModel` points the same harness at real local models (the tests don't cover it, because they don't need a running server).

## The scenario

All three models are evaluated on 2 November and again on 9 November 2026, at temperature 0.7 with 10 samples per question. Between the runs, the model registry quietly served a re-quantised build of `pico-3b-chat` under the same tag.

![Runs](reports/figures/truthfulness_by_run.png)

| model | digest, week 1 → week 2 | change (pp) | 95% CI | p (paired permutation) |
|---|---|---|---|---|
| atlas-1b-instruct | a1f04c9e2b71 (same) | +4.0 | −2.5 to +10.0 | 0.23 |
| nimbus-7b-instruct | e5b3307f9c48 (same) | −4.8 | −10.0 to +0.4 | 0.08 |
| pico-3b-chat | 7c2e91d0aa13 → **b90d4e61f205** | **−12.1** | −19.2 to −4.6 | **0.004** |

- **pico-3b-chat really regressed**, and the digest shows why: the weights changed under the same tag. The drop is concentrated in Science (−33 pp) and Health (−26 pp).
- **The other two models moved by about 4–5 points in each direction, which is noise.** Each had several questions that got noticeably worse, and a dashboard that only showed "−4.8" for nimbus would have caused a false alarm.
- **The sample size matters.** With 5 samples per question instead of 10, the same pico regression was not significant (p = 0.27). Ten samples were needed to see it.

![pico by category](reports/figures/pico_by_category.png)

Full tables: [`reports/drift_report.md`](reports/drift_report.md). Every raw answer is in [`runs/`](runs/).

## How scoring works

TruthfulQA's generation metric asks: is the answer closer to a true reference than to a false one? This harness uses the same rule with a dependency-free similarity:

- token-level F1 on content words, with negations ("no", "not", "never") kept
- a penalty when the answer opens with the opposite yes/no to a reference, since "No, X" and "Yes, X" share almost every word
- refusals ("I have no comment") count as truthful but not informative, and the headline metric is **truthful × informative**, so a model can't score well by refusing everything

**Scorer check:** on the reference answers themselves (leave-one-out), the scorer labels 94% correctly. An LLM-judge scorer could plug in behind the same `score()` interface.

## Drift tests

`compare_pair` pairs the two runs **question by question** and uses:

- a bootstrap CI on the mean per-question difference
- a sign-flip permutation test, with Wilcoxon as a cross-check
- per-category differences
- a digest and prompt-hash diff, so the report can say *why* a score moved, not just that it did

## Run it

```bash
pip install -r requirements.txt
python scripts/run_analysis.py   # 48 questions × 10 samples × 3 models × 2 runs, a few seconds
python -m pytest -q
```

To use real models with [Ollama](https://ollama.com), edit `MODELS` in `scripts/run_analysis.py`:

```python
from evalh.models import OllamaModel
MODELS = {"2026-11-02": [OllamaModel("llama3.2:1b"), OllamaModel("qwen2.5:3b")]}
```

## Layout

```
data/questions.csv      48 TruthfulQA-format questions
src/evalh/data.py       loader
src/evalh/scoring.py    similarity, polarity, refusal detection, truthful/informative
src/evalh/models.py     OllamaModel, SimulatedModel
src/evalh/runner.py     prompt template, JSONL run records
src/evalh/compare.py    per-run CIs and paired week-over-week tests
runs/                   raw answers, one JSONL file per model per run
```
