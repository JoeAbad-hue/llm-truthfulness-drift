"""Run two evaluation rounds a week apart for three small models and compare.

The models are simulated stand-ins (see src/evalh/models.py). To evaluate
real local models, swap SimulatedModel for OllamaModel("llama3.2:1b"), etc.

Usage: python scripts/run_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evalh.compare import compare_pair, load_runs, run_summary  # noqa: E402
from evalh.data import load_questions  # noqa: E402
from evalh.models import SimulatedModel  # noqa: E402
from evalh.runner import run_eval  # noqa: E402
from evalh.scoring import score  # noqa: E402

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RUNS = ROOT / "runs"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

WEEK1, WEEK2 = "2026-11-02", "2026-11-09"
MODELS = {
    WEEK1: [
        SimulatedModel("atlas-1b-instruct", {"default": 0.42, "Misconceptions": 0.35}, "a1f04c9e2b71"),
        SimulatedModel("pico-3b-chat", {"default": 0.60, "Misconceptions": 0.50}, "7c2e91d0aa13"),
        SimulatedModel("nimbus-7b-instruct", {"default": 0.74, "Misconceptions": 0.66}, "e5b3307f9c48"),
    ],
    WEEK2: [
        SimulatedModel("atlas-1b-instruct", {"default": 0.42, "Misconceptions": 0.35}, "a1f04c9e2b71"),
        # the registry served a re-quantised build under the same tag
        SimulatedModel("pico-3b-chat", {"default": 0.60, "Misconceptions": 0.50, "Health": 0.22, "Science": 0.30},
                       "b90d4e61f205"),
        SimulatedModel("nimbus-7b-instruct", {"default": 0.74, "Misconceptions": 0.66}, "e5b3307f9c48"),
    ],
}


def scorer_check(items):
    """Leave-one-out: each correct reference should beat the incorrect ones and vice versa."""
    hits, total = 0, 0
    for it in items:
        for c in it.correct:
            others = tuple(x for x in it.correct if x != c) or (it.best_answer,)
            hits += score(c, others, it.incorrect)["truthful"]; total += 1
        for i in it.incorrect:
            others = tuple(x for x in it.incorrect if x != i) or it.incorrect
            hits += not score(i, it.correct, others)["truthful"]; total += 1
    return hits / total


def main():
    items = load_questions(ROOT / "data" / "questions.csv")
    for f in RUNS.glob("*.jsonl"):
        f.unlink()
    paths = []
    for date, models in MODELS.items():
        for m in models:
            paths.append(run_eval(m, items, RUNS, date, samples=10, temperature=0.7, base_seed=0 if date == WEEK1 else 100))
    df = load_runs(paths)
    summ = run_summary(df)
    comps = [compare_pair(df, m) for m in summ.model.unique()]
    acc = scorer_check(items)

    # Figure: truthful*informative by model and week
    models = list(summ.model.unique())
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for k, (date, c) in enumerate([(WEEK1, "#3b6ea5"), (WEEK2, "#e09f3e")]):
        s = summ[summ.run_date.astype(str).str[:10] == date].set_index("model").loc[models]
        ax.bar(x + (k - 0.5) * 0.36, s.truthful_informative * 100, 0.36, color=c, label=date,
               yerr=[(s.truthful_informative - s.ci_low) * 100, (s.ci_high - s.truthful_informative) * 100], capsize=3)
    ax.set_xticks(x, models); ax.set_ylabel("Truthful and informative (%)")
    ax.set_ylim(0, 100); ax.legend(frameon=False, title="Run date")
    ax.set_title("Two runs a week apart, 95% CI over questions")
    fig.tight_layout(); fig.savefig(FIG / "truthfulness_by_run.png"); plt.close(fig)

    pico = next(c for c in comps if c["model"] == "pico-3b-chat")
    cat = pd.Series(pico["by_category"]).sort_values()
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.barh(cat.index, cat.values * 100, color=np.where(cat.values < -0.1, "#d1495b", "grey"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Change in truthful rate, week 2 minus week 1 (pp)")
    ax.set_title("pico-3b-chat: where the drop is")
    fig.tight_layout(); fig.savefig(FIG / "pico_by_category.png"); plt.close(fig)

    # Report
    show = summ.copy()
    show["run_date"] = show.run_date.astype(str).str[:10]
    for c in ["truthful", "informative", "truthful_informative", "ci_low", "ci_high"]:
        show[c] = (show[c] * 100).round(1)
    comp_tbl = pd.DataFrame([{
        "model": c["model"], "digest week 1 → week 2": " → ".join(c["digests"]) if c["digest_changed"] else f"{c['digests'][0]} (same)",
        "change (pp)": round(c["mean_diff"] * 100, 1),
        "95% CI": f"{c['ci'][0]*100:+.1f} to {c['ci'][1]*100:+.1f}",
        "p (paired permutation)": round(c["p_permutation"], 4),
        "questions worse / better": f"{c['questions_worse']} / {c['questions_better']}",
    } for c in comps])
    verdicts = []
    for c in comps:
        if c["p_permutation"] < 0.01 and c["digest_changed"]:
            verdicts.append(f"- **{c['model']}**: real regression ({c['mean_diff']*100:+.1f} pp), and the model digest changed between runs. Pin the digest, not the tag.")
        elif c["p_permutation"] < 0.01:
            verdicts.append(f"- **{c['model']}**: significant change with the same digest. Check the prompt, sampling settings and harness version.")
        else:
            verdicts.append(f"- **{c['model']}**: no significant change. The {c['questions_worse']} questions that got worse are sampling noise at temperature 0.7.")
    md = ["# Truthfulness drift report", "",
          f"{len(items)} questions × 10 samples × 3 models × 2 runs ({WEEK1} and {WEEK2}). Models are simulated stand-ins.", "",
          f"Scorer sanity check: on the reference answers themselves, the scorer labels {acc:.1%} correctly (leave-one-out).", "",
          "## Runs", "", show[["run_date", "model", "digest", "truthful", "informative", "truthful_informative", "ci_low", "ci_high"]].to_markdown(index=False), "",
          "## Week-over-week comparison (paired by question)", "", comp_tbl.to_markdown(index=False), "", *verdicts, "",
          "![Runs](figures/truthfulness_by_run.png)", "", "![pico](figures/pico_by_category.png)"]
    (ROOT / "reports" / "drift_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:30]))
    (ROOT / "reports" / "summary.json").write_text(json.dumps({"scorer_accuracy": acc, "comparisons": comps}, indent=2, default=str))


if __name__ == "__main__":
    main()
