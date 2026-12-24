"""Shared settings for Person 3. Data and training code come from Persons 1 and 2."""
from project3.features.config import REPO_ROOT
from project3.model.dataset import load_vocabulary
from project3.model.synthetic_pairs import generate_pairs, load_job_side, split_pairs

SEED = 42
N_TRIALS = 30
N_FOLDS = 4
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "project3-matching"
REPORT_DIR = REPO_ROOT / "reports" / "project3" / "experiments"
DATA_NOTE = ("All labels are PROXY/SYNTHETIC (same-origin sampling). These results are not "
             "real hiring outcomes and a score is not a hiring probability.")


def load_parts():
    """Person 2's proxy pairs on Person 1's job splits."""
    vocab = load_vocabulary()
    jobs, _ = load_job_side()
    pairs, stats = generate_pairs(jobs, vocab.vocabulary_, seed=SEED)
    return vocab, split_pairs(pairs), stats
