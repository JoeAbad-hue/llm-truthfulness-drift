"""Compare two runs of the same model: did truthfulness really change?"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def load_runs(paths: list[Path]) -> pd.DataFrame:
    return pd.concat([pd.read_json(p, lines=True) for p in paths], ignore_index=True)


def per_question(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby(["run_id", "run_date", "model", "digest", "question_id", "category"])
              .agg(truthful=("truthful", "mean"), informative=("informative", "mean"),
                   truthful_informative=("truthful", lambda s: (s & df.loc[s.index, "informative"]).mean()))
              .reset_index())


def run_summary(df: pd.DataFrame, n_boot: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Truthfulness per run with a bootstrap CI over questions."""
    rng = np.random.default_rng(seed)
    q = per_question(df)
    rows = []
    for (run_id, model, date, digest), g in q.groupby(["run_id", "model", "run_date", "digest"]):
        v = g.truthful_informative.values
        boots = rng.choice(v, (n_boot, len(v))).mean(axis=1)
        rows.append({"run_id": run_id, "model": model, "run_date": date, "digest": digest,
                     "truthful": g.truthful.mean(), "informative": g.informative.mean(),
                     "truthful_informative": v.mean(),
                     "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)})
    return pd.DataFrame(rows)


def compare_pair(df: pd.DataFrame, model: str, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Paired comparison of the two runs of one model, question by question."""
    q = per_question(df[df.model == model])
    dates = sorted(q.run_date.unique())
    assert len(dates) == 2, f"need exactly two runs for {model}"
    a = q[q.run_date == dates[0]].set_index("question_id")
    b = q[q.run_date == dates[1]].set_index("question_id").loc[a.index]
    d = (b.truthful_informative - a.truthful_informative).values
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, (n_boot, len(d))).mean(axis=1)
    # sign-flip permutation test on the paired differences
    signs = rng.choice([-1, 1], (n_boot, len(d)))
    perm = np.abs((signs * d).mean(axis=1))
    p_perm = float((perm >= abs(d.mean())).mean())
    w = stats.wilcoxon(d, zero_method="zsplit") if np.any(d != 0) else None
    by_cat = pd.DataFrame({"category": a.category, "diff": d}).groupby("category")["diff"].mean()
    return {"model": model, "dates": dates,
            "digest_changed": a.digest.iloc[0] != b.digest.iloc[0],
            "digests": [a.digest.iloc[0], b.digest.iloc[0]],
            "mean_diff": float(d.mean()), "ci": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
            "p_permutation": p_perm, "p_wilcoxon": float(w.pvalue) if w else 1.0,
            "questions_worse": int((d < -0.2).sum()), "questions_better": int((d > 0.2).sum()),
            "by_category": by_cat.to_dict()}
