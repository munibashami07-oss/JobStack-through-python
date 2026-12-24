"""Load the model logged in MLflow in a fresh process and score one demo pair.

    python -m project3.experiments.load_model
"""
import json

import mlflow
import mlflow.pytorch
import torch

from project3.experiments.common import REPORT_DIR, TRACKING_URI
from project3.model.config import MODEL_DIR
from project3.model.dataset import PairDataset, collate, encode_pairs, load_demo_pairs
from project3.model.inference import MatchScorer


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    run_id = json.loads((REPORT_DIR / "selected_run.json").read_text(encoding="utf-8"))["run_id"]
    model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")
    model.eval()
    # The vocabulary and preprocessor are stored in the checkpoint, not in the MLflow model.
    scorer = MatchScorer.from_checkpoint(MODEL_DIR / "matching_model_tuned.pt")
    pair = load_demo_pairs()[0]
    batch = collate([PairDataset(encode_pairs([pair], scorer.vocab), scorer.preprocessor)[0]])
    with torch.no_grad():
        logit = model(batch["job_idx"], batch["job_mask"], batch["cand_idx"], batch["cand_mask"], batch["numeric"])
    print("Demo pair:", pair.pair_id, "(synthetic)")
    print("Numeric input shape:", tuple(batch["numeric"].shape), "Output shape:", tuple(logit.shape))
    print("Compatibility score:", round(torch.sigmoid(logit).item(), 4), "(not a hiring probability)")


if __name__ == "__main__":
    main()
