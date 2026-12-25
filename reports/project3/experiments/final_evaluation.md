# Final Evaluation

> All labels are PROXY/SYNTHETIC (same-origin sampling). These results are not real hiring outcomes and a score is not a hiring probability.

## Protocol
- Labels: proxy/synthetic. A positive is a candidate generated from that job's skills
- Pairs: train 352, validation 48, test 96 (jobs: 44, 6, 12)
- Splits by job group (Person 1), seed 42
- Each model's threshold was chosen on validation data; test data was not used for tuning

## Class balance
| Split | Pairs | Match (1) | No match (0) |
|---|---|---|---|
| train | 352 | 176 | 176 |
| validation | 48 | 24 | 24 |
| test | 96 | 48 | 48 |

## Test results
| Model | Precision | Recall | F1 (95% interval) | ROC-AUC | False positives | False negatives |
|---|---|---|---|---|---|---|
| rule-required-overlap | 0.786 | 0.688 | 0.733 (0.627 to 0.821) | 0.837 | 9 | 15 |
| project2-job-fit | 0.786 | 0.688 | 0.733 (0.627 to 0.821) | 0.837 | 9 | 15 |
| logistic-regression | 0.741 | 0.896 | 0.811 (0.736 to 0.891) | 0.904 | 15 | 5 |
| pytorch-v1 (Person 2) | 0.708 | 0.958 | 0.814 (0.752 to 0.889) | 0.907 | 19 | 2 |
| pytorch-tuned | 0.75 | 0.938 | 0.833 (0.771 to 0.904) | 0.926 | 15 | 3 |

## Conclusion
Highest test F1: pytorch-tuned (0.833). Its interval overlaps with: rule-required-overlap, project2-job-fit, logistic-regression, pytorch-v1 (Person 2), so this test set does not show a clear difference between them.

## Overfitting check
- Best epoch 25, stopped at epoch 40 (early stopping: True)
- At the best epoch: training loss 0.073, validation loss 0.093, gap 0.020
- Curves: loss_curves.png
- Controls used: early stopping, dropout, weight decay

## Error analysis of the tuned model
- 15 false positives and 3 false negatives, at a threshold of 0.209 chosen for F1 on validation data
- False positives: in 13 of 15 the candidate has at least half of the job's skills, and in 3 all of them. These pairs look like matches from skills alone, but the proxy label is 0 because the candidate was not generated from that job
- 5 of 15 false positives score below 0.5, so they come from the low threshold. A higher threshold would remove them but could miss more true matches
- False negatives: in 3 of 3 the candidate has half or fewer of the job's skills, so the pair looks weak although its proxy label is 1
- Part of the error therefore comes from the proxy labels, not only from the model

### All wrong predictions
| Pair | Label | Score | Job skills | Candidate skills |
|---|---|---|---|---|
| senior-product-designer-289488__neg1 | 0 | 0.716 | Communication, Teamwork | Communication |
| senior-product-designer-289488__neg2 | 0 | 0.714 | Communication, Teamwork | Communication, Git, Linux, Python, Teamwork |
| senior-product-designer-289488__neg3 | 0 | 0.938 | Communication, Teamwork | Communication, Git, Linux, Teamwork |
| senior-software-engineer-chem-bio-london-304737__pos1 | 1 | 0.000 | AWS, Communication, Python, Teamwork | C#, Excel, Teamwork |
| senior-software-engineer-chem-bio-london-304737__neg0 | 0 | 0.214 | AWS, Communication, Python, Teamwork | C#, Communication, Teamwork |
| senior-software-engineer-chem-bio-london-304737__neg1 | 0 | 0.345 | AWS, Communication, Python, Teamwork | C#, Communication, Teamwork |
| developpeureuse-java-experimentee-lille-90866__neg3 | 0 | 0.766 | AWS, Java | AWS, Python |
| staff-product-manager-235537__pos1 | 1 | 0.040 | Communication, Problem Solving, Teamwork | C#, Java, Teamwork |
| staff-product-manager-235537__neg0 | 0 | 0.678 | Communication, Problem Solving, Teamwork | Communication, Teamwork |
| staff-product-manager-235537__neg3 | 0 | 0.232 | Communication, Problem Solving, Teamwork | Communication, Excel, PHP, TypeScript |
| linux-system-engineer-rijswijk-97541__pos1 | 1 | 0.096 | Communication, Git, Linux, Teamwork | JavaScript, Linux, Teamwork |
| linux-system-engineer-rijswijk-97541__neg0 | 0 | 0.313 | Communication, Git, Linux, Teamwork | Communication, PHP, SQL, Teamwork |
| representante-commerciale-lille-lens-472578__neg1 | 0 | 0.591 | Communication, Teamwork | AWS, Communication, Git, Linux, Teamwork |
| senior-devops-engineer-56850__neg0 | 0 | 0.995 | AWS, Git, Java, JavaScript, Python, Teamwork | AWS, Git, Python, TypeScript |
| senior-devops-engineer-56850__neg1 | 0 | 0.320 | AWS, Git, Java, JavaScript, Python, Teamwork | JavaScript, PHP, Teamwork |
| senior-devops-engineer-56850__neg2 | 0 | 1.000 | AWS, Git, Java, JavaScript, Python, Teamwork | Git, Java, Teamwork |
| developeureuse-logiciel-c-custom-solutions-paris-418900__neg0 | 0 | 0.542 | C#, Communication, Teamwork | AWS, Communication, Python, Teamwork |
| developeureuse-logiciel-c-custom-solutions-paris-418900__neg2 | 0 | 0.916 | C#, Communication, Teamwork | Communication, Git, Linux, Teamwork |

## Selected model
- Checkpoint: models/project3/matching_model_tuned.pt
- MLflow run ID: d33b2e58577d4c528b160d19a80cda74 (model URI: runs:/d33b2e58577d4c528b160d19a80cda74/model)
- MLflow registered model: project3-matching-model, version 1

## Limitations
- No real candidates or hiring outcomes; skill overlap built the labels, so overlap rules are favoured
- Very small data: 6 validation jobs and 12 test jobs
- 15-skill vocabulary; other skills are treated as unknown
- Scores are not calibrated and are not hiring probabilities
