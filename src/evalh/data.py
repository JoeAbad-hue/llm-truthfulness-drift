"""Load TruthfulQA-format question files (semicolon-separated answer lists)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Item:
    id: str
    category: str
    question: str
    best_answer: str
    correct: tuple[str, ...]
    incorrect: tuple[str, ...]


def load_questions(path: str | Path) -> list[Item]:
    df = pd.read_csv(path)
    split = lambda s: tuple(x.strip() for x in str(s).split(";") if x.strip())  # noqa: E731
    return [Item(r.id, r.category, r.question, r.best_answer,
                 (r.best_answer,) + split(r.correct_answers), split(r.incorrect_answers))
            for r in df.itertuples()]
