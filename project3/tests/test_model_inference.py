"""The scoring interface: validation, determinism, explanations and the reference model."""
import pytest

from project3.model.config import TrainConfig
from project3.model.inference import InvalidPairInput, MatchScorer
from project3.model.reference_model import LogisticReference
from project3.model.train import train
from project3.tests._model_helpers import make_pairs, tiny_vocab

VOCAB = tiny_vocab()
TRAIN, VAL = make_pairs(80, seed=1), make_pairs(30, seed=2, split="val")


@pytest.fixture(scope="module")
def scorer():
    res = train(TRAIN, VAL, VOCAB, train_config=TrainConfig(epochs=10))
    return MatchScorer(res.model, res.preprocessor, VOCAB.vocabulary_, VOCAB.min_count)


PAIR = {"job_skills": ["Python", "SQL", "Git"], "candidate_skills": ["Python", "SQL", "Java"],
        "job_exp_years": 2, "candidate_exp_years": 3}


def test_result_shape_and_ranges(scorer):
    r = scorer.score(PAIR)
    assert 0.0 < r["score"] < 1.0 and isinstance(r["logit"], float)
    assert r["matched_skills"] == ["Python", "SQL"] and r["missing_skills"] == ["Git"]
    assert r["warnings"] == []


def test_scoring_is_deterministic_and_batch_equals_single(scorer):
    a, b = scorer.score(PAIR), scorer.score(PAIR)
    assert a == b
    batch = scorer.score_pairs([PAIR, {**PAIR, "candidate_skills": []}, PAIR])
    assert batch[0]["logit"] == batch[2]["logit"] == a["logit"]


@pytest.mark.parametrize("bad", [
    None, "Python", [], {"job_skills": []}, {"job_skills": None}, {"job_skills": "Python"},
    {"job_skills": ["Python"], "candidate_skills": "Python"}, {"job_skills": ["Python", 3]},
    {"job_skills": ["Python"], "candidate_skills": [None]}, {"job_skills": ["   "]},
    {"job_skills": ["Python"], "candidate_exp_years": -1}, {"job_skills": ["Python"], "job_exp_years": 61},
    {"job_skills": ["Python"], "candidate_exp_years": float("nan")}, {"job_skills": ["Python"], "candidate_exp_years": True},
    {"job_skills": ["Python"], "candidate_exp_years": "3"}, {"job_skills": ["x"] * 201},
])
def test_invalid_input_raises_a_clear_error(scorer, bad):
    with pytest.raises(InvalidPairInput):
        scorer.score(bad)


def test_missing_experience_and_empty_candidate_are_allowed(scorer):
    r = scorer.score({"job_skills": ["Python"], "candidate_skills": []})
    assert 0.0 < r["score"] < 1.0 and "the candidate has no recognised skills" in r["warnings"]


def test_unknown_skills_are_reported_not_dropped_silently(scorer):
    r = scorer.score({"job_skills": ["Python", "Docker"], "candidate_skills": ["Python", "Documents", "Flair"]})
    assert "Docker" in r["unmapped_job_skills"]
    assert set(r["unmapped_candidate_skills"]) == {"Documents", "Flair"}
    assert any("not in the model vocabulary" in w for w in r["warnings"])


def test_scorer_encoding_uses_checkpoint_compatibility_counts(scorer):
    from project3.model.inference import _validate_pair

    example = _validate_pair({
        "job_skills": ["Python", ".NET", "Haskell"],
        "candidate_skills": ["Python", ".NET"],
    })
    _, encoded = scorer._logits([example])

    assert encoded.numeric_raw[0, :4].tolist() == [1.0, 0.0, 2.0, 2.0]
    assert set(encoded.unmapped_job[0]) == {".NET", "Haskell"}


def test_tuned_checkpoint_scores_with_training_compatible_numeric_counts():
    from project3.model.config import MODEL_DIR
    from project3.model.inference import _validate_pair

    tuned = MatchScorer.from_checkpoint(MODEL_DIR / "matching_model_tuned.pt")
    pair = {
        "job_skills": ["Python", ".NET", "Haskell"],
        "candidate_skills": ["Python", ".NET"],
    }
    result = tuned.score(pair)

    assert 0.0 <= result["score"] <= 1.0
    encoded = tuned._logits([_validate_pair(pair)])[1]
    assert encoded.numeric_raw[0, :4].tolist() == [1.0, 0.0, 2.0, 2.0]


def test_overlong_skill_lists_are_truncated_with_a_warning(scorer):
    many = [f"Skill{i}" for i in range(60)]
    r = scorer.score({"job_skills": ["Python"], "candidate_skills": many})
    assert any("truncated" in w for w in r["warnings"])


def test_adding_a_required_skill_never_lowers_the_score_here(scorer):
    base = scorer.score({**PAIR, "candidate_skills": ["Python"]})["score"]
    more = scorer.score({**PAIR, "candidate_skills": ["Python", "SQL", "Git"]})["score"]
    assert more > base


def test_masked_skill_scores_and_validation(scorer):
    full = scorer.score(PAIR)["score"]
    assert scorer.score_with_skill_masked(PAIR, "SQL") != full
    assert scorer.score_with_skill_masked(PAIR, "Teamwork") == full         # not held: nothing removed
    assert scorer.score_with_skill_masked(PAIR, "python", side="job") != full
    with pytest.raises(ValueError):
        scorer.score_with_skill_masked(PAIR, "SQL", side="other")
    with pytest.raises(InvalidPairInput):
        scorer.score_with_skill_masked({"job_skills": ["Python"], "candidate_skills": []}, "Python", side="job")


def test_explanations_only_use_supplied_skills(scorer):
    out = scorer.skill_contributions(PAIR)
    assert {e["skill"] for e in out["matched"]} == {"Python", "SQL"}      # held by the candidate AND required
    assert {e["skill"] for e in out["missing"]} == {"Git"}                # required, not held
    assert out["score"] == scorer.score(PAIR)["score"]
    deltas = [abs(e["delta"]) for e in out["matched"]]
    assert deltas == sorted(deltas, reverse=True)


def test_explanation_for_full_match_has_no_missing_skills(scorer):
    out = scorer.skill_contributions({**PAIR, "candidate_skills": ["Python", "SQL", "Git"]})
    assert out["missing"] == [] and len(out["matched"]) == 3


# ------------------------------------------------------------------ reference model
def test_reference_model_has_the_same_interface_and_beats_chance():
    ref = LogisticReference(VOCAB.vocabulary_).fit(TRAIN)
    scores = ref.score_pairs(VAL)
    assert all(0 <= s["score"] <= 1 for s in scores)
    labels = [p.label for p in VAL]
    acc = sum((s["score"] > 0.5) == bool(y) for s, y in zip(scores, labels)) / len(labels)
    assert acc > 0.7
    assert set(ref.coefficients) >= {"f_overlap_required", "f_exp_compat__missing"}


def test_reference_model_needs_fit_and_labels():
    with pytest.raises(RuntimeError):
        LogisticReference(VOCAB.vocabulary_).score(PAIR)
    from dataclasses import replace
    with pytest.raises(ValueError):
        LogisticReference(VOCAB.vocabulary_).fit([replace(TRAIN[0], label=None)])
