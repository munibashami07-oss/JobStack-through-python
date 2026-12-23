# Inference profile (Person 2)

Model: `matching_model_v1.pt` (3,217 parameters, 12.6 KB of weights, about 18 KB checkpoint).
Measured with `python -m project3.model.profile_inference`.

## Measured on the team laptop (reference numbers)
Windows 11, Python 3.13.16, torch 2.16.0+cpu, 12 logical CPUs (torch used 10 threads).

| Measure | Value |
| --- | --- |
| Single pair, median latency | 0.43 ms |
| Single pair, 95th percentile | 0.55 ms |
| Batch throughput (batch of 256) | about 5,300 pairs/s |
| Python heap peak while scoring one batch of 256 | about 351 KB |
| Deterministic in eval mode (same input, same output) | yes |

## For comparison: a different environment
Linux, Python 3.12.3, torch 2.16.0, one CPU thread: median 0.31 ms, p95 0.66 ms, about 24,900 pairs/s,
heap peak about 325 KB. Latency is similar; batch throughput differs by about 5x. The model is tiny, so
thread start-up cost is likely to matter on the laptop's 10-thread setting, but this was not investigated.

## Notes
* Latency includes input validation, skill resolution, feature computation and the forward pass.
* Memory is Python heap only (`tracemalloc`); the process also holds the torch runtime, which is far larger.
* Loading the checkpoint is a one-time cost. Keep one `MatchScorer` per process (for example one per
  server worker), not one per request.
* Results come from one run each; rerun the command on the deployment machine before quoting numbers
  for it.
* Training on the team laptop reproduced the reference run exactly (best epoch 24, validation accuracy
  0.917, validation AUC 0.986), so the checkpoint is reproducible across these two environments.
