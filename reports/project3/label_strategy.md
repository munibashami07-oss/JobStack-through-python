# Label Strategy — Project 3 Matching Dataset (Person 1)

## Finding: no real match labels exist

A complete search of the repository found **no candidate profiles, no
application records, no hiring outcomes, and no shortlisting data**.

The existing datasets contain:

- 300 job postings (Project 1 output)
- 110 sales-role postings with salary information (Project 2 output)
- No candidate CVs, resumes, or applicant records of any kind

**Conclusion:** Verified real-world match labels are unavailable. This is a
hard dataset limitation, not a modelling choice.

## What we do NOT do

- We do not invent candidate profiles and claim they are real.
- We do not assign match labels to real job postings and present them as
  ground truth.
- We do not use proxy labels in reported evaluations without disclosing them.

## Synthetic demonstration set (approved for pipeline testing)

A small set of **9 explicitly synthetic pairs** has been created in
`project3/data/demo/demo_pairs_SYNTHETIC.json`.

Purpose: testing that model I/O, feature shapes, and training loops work
correctly end-to-end. Not for performance evaluation.

Every record in this file has:
- `is_synthetic = true`
- `label_source = "synthetic_demo"`
- `candidate_id` starting with `"SYNTHETIC_"`

**These records must never be mixed into real training or evaluation data**
without explicit documentation that they are synthetic.

## Proposed proxy-label strategies (pending team/instructor approval)

The following approaches could generate training labels from existing signals.
None are implemented yet. Team approval is required before use.

| Strategy | Label rule | Risk |
|----------|-----------|------|
| `proxy_skill_overlap_threshold` | label=1 if overlap_required ≥ 0.7, else 0 | Circular: a model trained on this learns the threshold, not hiring reality |
| `proxy_experience_and_overlap` | label=1 if overlap ≥ 0.5 AND exp_compat ≥ 0 | Stronger signal but still synthetic construct |
| `proxy_scrape_applications` | Scrape real job applications from public sources | Privacy / legal risk; scraping quality uncertain |
| `proxy_expert_annotation` | Have domain experts label a subset of pairs | Expensive; best quality |

## Recommendation

Before Person 2 trains the neural network on any labelled data:

1. The team and instructor must review and approve which label strategy to use.
2. Any evaluation metric reported as model "accuracy" or "AUC" must state
   clearly whether it is measured against synthetic labels or real outcomes.
3. If proxy labels are used, the report must include a sensitivity analysis
   showing how results change under different threshold values.

## References

- `project3/data/demo/demo_pairs_SYNTHETIC.json` — the demo set
- `reports/project3/data_quality_report.md` — dataset coverage findings
- `project3/features/pair_schema.py` — `label_source` field validation
