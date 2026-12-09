"""Median baselines (Person 2)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class MedianBaseline(BaseEstimator, RegressorMixin):
    """Predict the median salary, globally or per segment.

    segment_col=None -> global median.
    Otherwise the median of the segment, falling back to the global median when
    the segment has fewer than ``min_count`` training rows or is unseen.
    """

    def __init__(self, segment_col=None, min_count=5):
        self.segment_col = segment_col
        self.min_count = min_count

    def fit(self, X, y):
        y = pd.Series(np.asarray(y, dtype=float))
        self.global_median_ = float(y.median())
        self.segment_medians_ = {}
        if self.segment_col is not None:
            seg = pd.Series(X[self.segment_col].to_numpy())
            for name, grp in y.groupby(seg.fillna("missing")):
                if len(grp) >= self.min_count:
                    self.segment_medians_[name] = float(grp.median())
        return self

    def predict(self, X):
        if self.segment_col is None:
            return np.full(len(X), self.global_median_)
        seg = pd.Series(X[self.segment_col].to_numpy()).fillna("missing")
        return seg.map(self.segment_medians_).fillna(self.global_median_).to_numpy()
