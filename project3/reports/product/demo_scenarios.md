# Demo Scenarios — Project 3 Matching System (Person 4)

All candidate profiles and matching labels in these scenarios are synthetic.
The API score is produced by the tuned checkpoint; it must not be interpreted
as a hiring probability. No fixed score values are published here because
scores are checkpoint outputs and should be read from the live response.

## Request shape

```json
{
  "candidate_id": "SYNTHETIC_strong_01",
  "job_id": "demo_job_strong_01",
  "candidate_skills": ["Python", "SQL", "Git", "JavaScript", "React"],
  "candidate_experience_years": 4
}
```

The service resolves the pair, sends skills and experience to Person 2's
`MatchScorer`, and returns `compatibility_score`, `model_logit`, and
`score_source="trained_model"`. Person 4's response also retains descriptive
feature summaries and skill lists; those summaries are not model attributions.

The nine entries in `project3/data/demo/demo_pairs_SYNTHETIC.json` provide
strong, partial, and weak illustrative pairs. Their labels are assigned by
construction, not derived from real candidates, applications, or hiring
outcomes. The trained model itself was also evaluated using proxy/synthetic
labels; apparent score ordering is not evidence of real-world performance.

## Skill edge cases

- A job with no nonblank skills is rejected as invalid input because the
  scorer requires at least one job skill.
- An empty candidate skill list is accepted and the scorer warning is
  preserved in the response.
- Rare canonical skills remain visible as excluded skills and may contribute
  to the checkpoint's broad numeric skill counts; they do not receive a
  vocabulary-specific identity in model sequences.
- Unresolved skills are reported and not included in canonical numeric counts.

## Checkpoint failures

The tuned checkpoint is required. A missing, corrupt, or incompatible
checkpoint returns the typed model-unavailable error; the service does not
substitute the historical interim formula.
