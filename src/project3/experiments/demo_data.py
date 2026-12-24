"""SYNTHETIC DATA - only for checking that the pipeline runs.
Replace load_demo_data() with Person 1's real splits. Never report these numbers."""
import numpy as np

# Column order of the features
FEATURES = ["required_overlap", "preferred_overlap", "experience_gap"]


def _make(n, rng):
    x = np.column_stack([rng.random(n), rng.random(n), rng.uniform(-3, 3, n)])
    signal = 3 * x[:, 0] + x[:, 1] + 0.4 * x[:, 2] - 2 + rng.normal(0, 0.7, n)
    return x, (signal > 0).astype(int)


def load_demo_data(seed=42):
    """Returns train and validation only. The test set stays out of tuning."""
    rng = np.random.default_rng(seed)
    return _make(400, rng), _make(100, rng)
