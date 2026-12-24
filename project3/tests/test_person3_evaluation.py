import numpy as np

from project3.evaluation.baselines import project2_job_fit, required_overlap
from project3.evaluation.metrics import best_threshold, evaluate, f1_interval
from project3.experiments.common import load_parts


def test_metrics_and_threshold():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    t = best_threshold(y, s)
    assert t == 0.8
    assert evaluate(y, s, t)["f1"] == 1.0
    assert f1_interval(y, s, t, ["a", "a", "b", "b"], repeats=50)[1] <= 1.0


def test_no_job_is_shared_between_splits():
    _, parts, _ = load_parts()
    jobs = {name: {p.job_id for p in pairs} for name, pairs in parts.items()}
    assert not jobs["train"] & jobs["val"]
    assert not jobs["train"] & jobs["test"]
    assert not jobs["val"] & jobs["test"]


def test_baseline_scores_are_in_range():
    vocab, parts, _ = load_parts()
    for scores in (required_overlap(parts["val"], vocab), project2_job_fit(parts["val"])):
        assert len(scores) == len(parts["val"])
        assert ((scores >= 0) & (scores <= 1)).all()
