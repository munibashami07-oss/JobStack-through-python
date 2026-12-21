# Inference profile (Person 2)

Model: `matching_model_v1.pt` (3,217 parameters, 12.6 KB of weights, 18 KB checkpoint).
Measured with `python -m project3.model.profile_inference` on **one CPU thread, Linux, Python 3.12.3,
torch 2.16.0**. These are sandbox numbers; rerun the command on the deployment machine and replace them.

| Measure | Value |
| --- | --- |
| Single pair, median latency | 0.31 ms |
| Single pair, 95th percentile | 0.66 ms |
| Batch throughput (batch of 256) | about 24,900 pairs/s |
| Python heap peak while scoring one batch of 256 | about 325 KB |
| Deterministic in eval mode (same input, same output) | yes |

Latency includes input validation, skill resolution, feature computation and the forward pass.
Memory is Python heap only (`tracemalloc`); the process also holds the torch runtime, which is much larger.
Loading the checkpoint is a one-time cost; keep one `MatchScorer` per process.
