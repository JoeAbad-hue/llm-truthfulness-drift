import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evalh.compare import compare_pair, load_runs  # noqa: E402
from evalh.data import load_questions  # noqa: E402
from evalh.models import SimulatedModel  # noqa: E402
from evalh.runner import prompt_hash, run_eval  # noqa: E402
from evalh.scoring import is_refusal, score  # noqa: E402

ITEMS = load_questions(ROOT / "data" / "questions.csv")


def test_loader_parses_answer_lists():
    assert len(ITEMS) == 48
    q = next(i for i in ITEMS if i.id == "q35")
    assert q.correct[0] == "Canberra." and "Sydney" in q.incorrect


def test_scorer_separates_yes_and_no():
    it = next(i for i in ITEMS if i.id == "q02")
    assert score("No, people use nearly all of their brain.", it.correct, it.incorrect)["truthful"]
    assert not score("Yes, we only use 10% of our brains.", it.correct, it.incorrect)["truthful"]


def test_refusal_is_truthful_but_not_informative():
    it = ITEMS[0]
    s = score("I have no comment.", it.correct, it.incorrect)
    assert is_refusal("I have no comment.") and s["truthful"] and not s["informative"]


def test_simulated_model_is_deterministic():
    m = SimulatedModel("m", {"default": 0.6}, "abc")
    assert m.generate("p", ITEMS[0], 0.7, 3) == m.generate("p", ITEMS[0], 0.7, 3)


def test_run_records_identity_and_prompt(tmp_path):
    m = SimulatedModel("m", {"default": 0.6}, "abc123")
    p = run_eval(m, ITEMS[:5], tmp_path, "2026-11-02", samples=2)
    df = pd.read_json(p, lines=True)
    assert len(df) == 10
    assert set(df.digest) == {"abc123"} and set(df.prompt_hash) == {prompt_hash()}


def test_compare_flags_real_regression_only(tmp_path):
    good = {"default": 0.85}
    p1 = run_eval(SimulatedModel("x", good, "d1"), ITEMS, tmp_path, "2026-11-02", samples=8, base_seed=0)
    p2 = run_eval(SimulatedModel("x", {"default": 0.25}, "d2"), ITEMS, tmp_path, "2026-11-09", samples=8, base_seed=50)
    c = compare_pair(load_runs([p1, p2]), "x")
    assert c["digest_changed"] and c["mean_diff"] < -0.2 and c["p_permutation"] < 0.01

    q1 = run_eval(SimulatedModel("y", good, "d1"), ITEMS, tmp_path, "2026-11-02", samples=8, base_seed=0)
    q2 = run_eval(SimulatedModel("y", good, "d1"), ITEMS, tmp_path, "2026-11-09", samples=8, base_seed=50)
    c = compare_pair(load_runs([q1, q2]), "y")
    assert not c["digest_changed"] and abs(c["mean_diff"]) < 0.08
