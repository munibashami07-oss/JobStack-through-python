"""Proxy pair generator (leakage, reproducibility, labelling) and the sanity checks."""
import pytest

from project3.model.config import TrainConfig
from project3.model.dataset import load_vocabulary
from project3.model.inference import MatchScorer
from project3.model.sanity_checks import label_shuffle_check, memorize_small_subset, sensitivity_check
from project3.model.synthetic_pairs import LABEL_SOURCE, JobSide, generate_pairs, load_job_side, split_pairs
from project3.model.train import train
from project3.tests._model_helpers import SKILLS


def _jobs():
    cats = ["A", "B", "C"]
    out = []
    for i in range(24):
        sk = [SKILLS[i % 6], SKILLS[(i + 1) % 6], SKILLS[(i + 3) % 6]]
        out.append(JobSide(f"j{i}", sk, float(i % 4), cats[i % 3], f"g{i}", ["train", "train", "val", "test"][i % 4]))
    return out


def test_pairs_are_flagged_as_synthetic_proxy_labels():
    pairs, stats = generate_pairs(_jobs(), SKILLS)
    assert pairs and all(p.is_synthetic and p.label_source == LABEL_SOURCE and p.label in (0, 1) for p in pairs)
    assert stats["label_source"] == LABEL_SOURCE


def test_generation_is_reproducible_and_seed_dependent():
    a, _ = generate_pairs(_jobs(), SKILLS, seed=1)
    b, _ = generate_pairs(_jobs(), SKILLS, seed=1)
    c, _ = generate_pairs(_jobs(), SKILLS, seed=2)
    key = lambda ps: [(p.pair_id, tuple(p.candidate_skills), p.candidate_exp_years, p.label) for p in ps]
    assert key(a) == key(b) and key(a) != key(c)


def test_no_job_appears_in_more_than_one_split_and_pairs_follow_the_job_split():
    jobs = _jobs()
    split_of = {j.job_id: j.split for j in jobs}
    pairs, _ = generate_pairs(jobs, SKILLS)
    assert all(p.split == split_of[p.job_id] for p in pairs)
    seen = {}
    for p in pairs:
        assert seen.setdefault(p.job_id, p.split) == p.split


def test_classes_are_balanced_per_job_and_ids_unique():
    pairs, _ = generate_pairs(_jobs(), SKILLS, pos_per_job=3, neg_per_job=3)
    assert len({p.pair_id for p in pairs}) == len(pairs)
    assert sum(p.label == 1 for p in pairs) == sum(p.label == 0 for p in pairs)


def test_negatives_are_skipped_not_faked_when_no_other_job_exists():
    lone = [JobSide("j0", ["Python", "SQL"], 1.0, "A", "g0", "train")]
    pairs, stats = generate_pairs(lone, SKILLS)
    assert all(p.label == 1 for p in pairs) and stats["jobs_without_negatives"] == 1


def test_real_job_side_loads_and_keeps_person1_split():
    jobs, stats = load_job_side()
    assert stats["jobs_used"] == len(jobs) > 0
    assert {j.split for j in jobs} <= {"train", "val", "test"}
    assert all(len(j.skills) >= 2 for j in jobs)


@pytest.fixture(scope="module")
def real_parts():
    vocab = load_vocabulary()
    jobs, _ = load_job_side()
    return vocab, split_pairs(generate_pairs(jobs, vocab.vocabulary_)[0])


def test_model_can_memorise_a_small_subset(real_parts):
    vocab, parts = real_parts
    assert memorize_small_subset(parts["train"], vocab)["passed"]


def test_label_shuffle_runs_and_reports_both_aucs(real_parts):
    vocab, parts = real_parts
    out = label_shuffle_check(parts["train"], parts["val"], parts["test"], vocab, seeds=(0,))
    assert 0.0 <= out["shuffled_auc_mean"] <= 1.0 and out["real_label_auc_mean"] > out["shuffled_auc_mean"] - 0.2


def test_sensitivity_check_reports_fractions(real_parts):
    vocab, parts = real_parts
    res = train(parts["train"], parts["val"], vocab, train_config=TrainConfig(epochs=15))
    scorer = MatchScorer(res.model, res.preprocessor, vocab.vocabulary_, vocab.min_count)
    out = sensitivity_check(scorer, parts["val"][:12])
    assert out["n_add"] > 0 and 0.0 <= out["add_required_skill_raises_score"] <= 1.0
