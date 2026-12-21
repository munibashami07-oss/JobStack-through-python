"""Simple non-neural reference model with the same interface as the neural scorer (Person 2).

Logistic regression on Person 1's numeric feature block (median-imputed with missing indicators,
standardised). It exists to (1) show the data pipeline works, and (2) give a sanity check for the
neural result: if the neural model cannot beat this, the extra complexity is not justified.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from project3.model.config import NUMERIC_FEATURES
from project3.model.dataset import NumericPreprocessor, PairExample, encode_pairs, vocabulary_from_list
from project3.model.inference import _validate_pair


class LogisticReference:
    def __init__(self, vocabulary: Sequence[str], C: float = 1.0, class_weight: str | None = None, seed: int = 42):
        self.vocab = vocabulary_from_list(vocabulary)
        self.C, self.class_weight, self.seed = C, class_weight, seed
        self.preprocessor = NumericPreprocessor()
        self.clf: LogisticRegression | None = None

    def fit(self, examples: Sequence[PairExample]) -> "LogisticReference":
        enc = encode_pairs(examples, self.vocab)
        if np.isnan(enc.labels).any():
            raise ValueError("all training examples need a label")
        self.preprocessor.fit(enc.numeric_raw)
        self.clf = LogisticRegression(C=self.C, class_weight=self.class_weight, max_iter=1000, random_state=self.seed)
        self.clf.fit(self.preprocessor.transform(enc.numeric_raw), enc.labels.astype(int))
        return self

    def score_pairs(self, pairs: Sequence[Any]) -> list[dict]:
        """Same result keys as MatchScorer.score_pairs (score in [0, 1], logit)."""
        if self.clf is None:
            raise RuntimeError("fit the reference model first")
        examples = [_validate_pair(p) for p in pairs]
        enc = encode_pairs(examples, self.vocab)
        x = self.preprocessor.transform(enc.numeric_raw)
        logit = self.clf.decision_function(x)
        return [{"pair_id": ex.pair_id, "score": round(float(1 / (1 + np.exp(-l))), 4), "logit": round(float(l), 4)}
                for ex, l in zip(examples, logit)]

    def score(self, pair: Any) -> dict:
        return self.score_pairs([pair])[0]

    @property
    def coefficients(self) -> dict[str, float]:
        names = list(NUMERIC_FEATURES) + [f"{n}__missing" for n in ("f_exp_compat", "f_candidate_exp_years", "f_job_exp_years")]
        return dict(zip(names, self.clf.coef_[0].round(4).tolist()))
