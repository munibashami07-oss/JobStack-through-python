"""Measure inference behaviour: latency, throughput, memory and determinism (Person 2).

    python -m project3.model.profile_inference --checkpoint models/project3/matching_model_v1.pt
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
import tracemalloc

import torch

from project3.model.config import MODEL_DIR
from project3.model.inference import MatchScorer

SAMPLE = {"job_skills": ["Python", "SQL", "Git", "Communication"], "candidate_skills": ["Python", "SQL", "Excel"],
          "job_exp_years": 3, "candidate_exp_years": 2}


def profile(scorer: MatchScorer, n_single: int = 300, batch_size: int = 256, repeats: int = 20) -> dict:
    for _ in range(20):                      # warm-up
        scorer.score(SAMPLE)
    times = []
    for _ in range(n_single):
        t = time.perf_counter(); scorer.score(SAMPLE); times.append((time.perf_counter() - t) * 1000)
    times.sort()
    batch = [SAMPLE] * batch_size
    t = time.perf_counter()
    for _ in range(repeats):
        scorer.score_pairs(batch, batch_size)
    throughput = batch_size * repeats / (time.perf_counter() - t)
    tracemalloc.start(); scorer.score_pairs(batch, batch_size); peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    first, second = scorer.score(SAMPLE), scorer.score(SAMPLE)
    params = sum(p.numel() for p in scorer.model.parameters())
    return {
        "single_pair_latency_ms": {"median": round(statistics.median(times), 3), "p95": round(times[int(0.95 * len(times)) - 1], 3),
                                   "n": n_single},
        "batch_throughput_pairs_per_s": round(throughput, 1), "batch_size": batch_size,
        "python_heap_peak_kb_for_one_batch": round(peak / 1024, 1),
        "parameters": params, "weights_kb": round(params * 4 / 1024, 1),
        "deterministic_in_eval_mode": first == second,
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__), "cpu_count": os.cpu_count(),
                        "threads": torch.get_num_threads(), "platform": platform.platform()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(MODEL_DIR / "matching_model_v1.pt"))
    print(json.dumps(profile(MatchScorer.from_checkpoint(ap.parse_args().checkpoint)), indent=2))


if __name__ == "__main__":
    main()
