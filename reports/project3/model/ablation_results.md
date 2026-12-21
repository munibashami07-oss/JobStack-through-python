# Ablation results (Person 2)

Primary architecture: shared skill encoder + numeric block + MLP head (3,217 parameters).
Data: **proxy / synthetic pairs** (see `model_design.md`); 352 training and 48 validation pairs.
Each variant was trained with 5 seeds (0-4); numbers are means over seeds. Only the validation split
is used. The test split was not touched. Reproduce with `python -m project3.model.ablations`
(raw numbers: `ablation_results.csv`).

| Variant | Params | Val loss (mean, sd) | Val AUC | Val accuracy | Train accuracy | Best epoch |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| full (embeddings + numeric, dim 16) | 3,217 | 0.157 (0.031) | 0.989 | 0.925 | 0.942 | 32 |
| no numeric block | 2,897 | 0.263 (0.124) | 0.954 | 0.883 | 0.920 | 26 |
| no skill embeddings | 897 | 0.131 (0.007) | 0.994 | 0.958 | 0.903 | 75 |
| embedding dim 4 | 1,477 | 0.134 (0.027) | 0.994 | 0.946 | 0.941 | 56 |
| embedding dim 8 | 2,057 | 0.120 (0.028) | 0.994 | 0.950 | 0.950 | 53 |
| embedding dim 32 | 5,537 | 0.165 (0.053) | 0.986 | 0.929 | 0.948 | 33 |
| no dropout | 3,217 | 0.162 (0.030) | 0.988 | 0.917 | 0.938 | 26 |
| max pooling | 3,217 | 0.222 (0.029) | 0.976 | 0.896 | 0.950 | 30 |
| reference: logistic regression, numeric block | 11 | - | 0.997 | 0.958 | 0.898 | - |

## What the results do and do not show
* **The numeric overlap block carries the signal.** Removing it raises validation loss from 0.157 to
  0.263 and makes runs unstable (sd 0.124). Embeddings alone still reach AUC 0.954, so they can learn
  overlap from the skill interaction.
* **Skill embeddings add nothing here.** The numeric-only network (897 parameters) is as good as, or
  better than, the full one (0.131 vs 0.157 validation loss). The 11-parameter logistic regression
  has the best validation AUC (0.997). Expected, because the proxy labels are generated from skill
  overlap. **No claim that the neural model beats a simple baseline can be made from this data.**
* **Size.** Dimensions 4, 8 and 16 are indistinguishable at this validation size; 32 is slightly
  worse. Smaller is enough for 352 training pairs. Max pooling is worse than mean pooling.
* **Overfitting gap.** Training accuracy is 0.90-0.95 and validation accuracy 0.88-0.96, so there is no
  large gap; the validation set is too small (48 pairs, 6 jobs) to rank variants whose AUC differs by
  less than about 0.01.
* The reference model's higher validation accuracy than training accuracy (0.958 vs 0.898) is the
  signature of a very small validation set, not of a better model.
