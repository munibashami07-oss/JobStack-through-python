# Databricks notebooks

| Notebook | What it does |
| --- | --- |
| `project2_salary_databricks.ipynb` | Compares and trains the salary models |
| `project3_matching_databricks.ipynb` | Tunes, trains and evaluates the PyTorch matching model, with every run in MLflow |

Both use the code and data already in this repository.

## Run them

1. Sign in to [Databricks Free Edition](https://www.databricks.com/learn/free-edition).
2. Open **Workspace**, then **Create > Git folder**, and paste the URL of this GitHub repository.
3. In the Git folder, select the branch that contains these notebooks, then open `notebooks/databricks/`.
4. Open a notebook. In the **Environment** panel, set **Base environment** to **ML** (version 5) and click **Apply**.
5. Click **Run all**.

## See the results

- **MLflow:** open **Experiments** in the sidebar, then `jobstack-project2-salary` or `jobstack-project3-matching`.
- **Tables:** open **Catalog** and search for `jobstack_project2_model_comparison` or `jobstack_project3_model_comparison`.

## Notes

- For a quick check of Project 3, set `N_TRIALS = 5` in the setup cell. Use 30 for the real run.
- The notebooks do not change the models used by the live website.
- Free Edition has a daily usage limit. If compute stops, try again the next day.
