# project3/model (Person 2): PyTorch neural matching model

| File | Purpose |
| --- | --- |
| `config.py` | `ModelConfig`, `TrainConfig`, constants, default paths |
| `masking.py` | strict skill resolution, indexing, padding, masked pooling |
| `layers.py`, `network.py` | skill encoder, interaction block, scoring head, `MatchingNetwork` |
| `dataset.py` | `PairExample`, numeric preprocessor, `PairDataset`, `DataLoader` |
| `train.py` | training loop, early stopping, checkpointing (`python -m project3.model.train`) |
| `inference.py` | `MatchScorer`: load checkpoint, score pairs, explanation hooks |
| `reference_model.py` | logistic-regression reference with the same interface |
| `sanity_checks.py`, `ablations.py`, `profile_inference.py` | checks and experiments |
| `synthetic_pairs.py` | **proxy/synthetic** training pairs (not real outcomes) |

Reports: `reports/project3/model/` (`model_design.md`, `ablation_results.md`, `training_guide.md`,
`inference_profile.md`). Tuned inference checkpoint: `models/project3/matching_model_tuned.pt`.
Person 4 loads it through the cached loader in
`project3/inference/model_loader.py`; inference has no interim-score fallback.
Start with `reports/project3/model/model_design.md`, which lists the limits and the upstream issues.
