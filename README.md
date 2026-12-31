# VISTA 2.0 · Travel analytics and mode prediction

How often do people in Victoria use public transport? Explore 24,457 trips from the 2023–24 travel survey and see how the answer changes when you weight the sample.

**[Live Demo](https://vista-travel-analytics.vercel.app/)** · [Predict a trip](https://vista-travel-analytics.vercel.app/#predict) · [View Code](demo/)

Switch between **Sample** and **Survey weighted** in the dashboard. Then try **Work commute** and change a trip detail to see how the predicted mode changes. The public page uses a fixed export of the SQL results and runs XGBoost in your browser.

## Counting each trip once

Some trips have several stops. Joining every stop directly to its trip would count the same survey weight more than once and inflate the total by **15.17%**. The warehouse groups stops by trip before joining them.

This project grew out of a [four-person university study](#data-and-project-history). The local version loads six CSVs into PostgreSQL, builds and checks the tables with dbt, then serves the results in Streamlit. The model evaluation holds out entire households.

[Findings and SQL](docs/findings.md) · [Warehouse and ERD](docs/warehouse.md) · [Model evaluation](docs/model.md) · [Validation](docs/validation.md) · [Runbook](docs/runbook.md)

![Live local Streamlit overview showing sample sizes, regional mode shares and the effect of survey weights](docs/dashboard.png)

## Run locally

From the repository root with Docker Compose v2, Make and the included CSVs, run

```bash
make demo
```

Open [the dashboard](http://127.0.0.1:8501). The command starts PostgreSQL, builds and checks the warehouse, publishes the views in one transaction, trains the classifier and starts Streamlit. The first image build needs package downloads. Data stays on local volumes and read-only input mounts. No cloud account or Airflow installation is required.

```bash
make test          # Legacy tests, model selection, grouped evaluation and UI
make integration   # Synthetic revisions, dbt, incident recovery and ML smoke
make full-test     # Separate local regression against the 69f06e1 snapshot
make down          # Stop services and retain the named volumes
```

For analytics only, run `make run` followed by `make dashboard`. Use `make train` separately when you want predictions. Refreshing a page never trains a model.

Screenshots from the local run · [Trip complexity](docs/complexity.png) · [Data quality](docs/quality.png) · [Model evaluation](docs/evaluation.png)

## How the data moves

```mermaid
flowchart LR
  CSV[Six VISTA CSVs] --> I[Python validation and COPY]
  I --> R[(PostgreSQL raw and audit)]
  R --> D[dbt staging and intermediate]
  D --> M[Isolated facts and marts]
  M --> G{dbt tests and Pandas checks}
  G -->|Pass| V[Atomic publication]
  G -->|Fail| F[Keep prior views]
  V --> S[Streamlit]
  V --> T[Household grouped training]
  T --> B[Local model and scores]
  B --> S
  V --> E[Aggregate export]
  E --> W[Static web demo]
  B --> F[Inference parameters]
  F --> W
  A[Optional Airflow] -. runs the same CLI .-> I
```

Input hashes identify a survey snapshot. Each rebuild has its own schema. The CLI aggregates Stops by trip before the join and keeps both journey types at journey grain. See [the dbt lineage, keys and denominators](docs/warehouse.md) and [a measured query plan](docs/query-plan.md).

## Three results you can reproduce

| Question | Verified on the 2023–24 extract |
|---|---|
| How does mode share vary? | Among Greater Melbourne residents, weighted public transport share was **6.51% on weekdays** and **2.61% on weekends**. Weighting raised the Shepparton SA4 weekend car estimate from 91.20% to 92.31% across 432 sampled trips. |
| Which trips have multiple segments? | **1,769** trips had at least two stop rows. Off-peak education had the highest rate among groups with at least 100 trips, 122/528. A direct join would inflate total trip weight by **15.17%**. The published fact preserves 24,457 trips and 16,593,774.91 total weight. |
| Can the model generalise to new households? | XGBoost selected by five-fold household CV scored **0.379 macro-F1** and **0.440 balanced accuracy** on 4,935 trips from 546 unseen households in Compose. It detected only **9 of 72** cycling trips. [Confusion matrix and sensitivity analysis](docs/model.md) |

The all-mode dashboard includes Other. The separate ML mart contains 24,199 trips across four classes, including School Bus under Public Transport. In v1's random trip split, 4,801 of 4,840 test trips came from households also present in training. Its historical 0.610 macro-F1 and 0.752 balanced accuracy also used recorded distance and trip sequence. Both the evaluation design and inputs changed.

## Data and project history

The [Victorian Government VISTA catalogue](https://discover.data.vic.gov.au/dataset/victorian-integrated-survey-of-travel-and-activity-vista) and [six archived dictionaries](descriptions/) describe the July 2023–June 2024 survey. The archived metadata lists Creative Commons Attribution 4.0 International. This project groups the original modes, derives time periods and computes estimates from the supplied extract. [File fingerprints and scope](docs/validation.md) identify the exact inputs.

`homeregion_ASGS` describes **residence**. The extract covers 22,127 trips by Greater Melbourne residents and 2,330 by Shepparton SA4 residents. Use `origlga` and `destlga` for trip endpoints. Survey weights give descriptive point estimates. Small groups can be unstable, and the analysis does not establish causal effects.

The [course report](Report_first_edtion.pdf) credits Group W01G4 members Jizhu Yang, Francois Li, Juntao Zeng and Ning He. Francois Li led the four-person team. After the course, he built the PostgreSQL warehouse and dashboard and revised the evaluation to keep households separate across data splits.

The original cleaning, correlation, clustering and modelling scripts, results and report remain available. The v1 Python package, classic classifiers, SHAP reports and predictor still run via [the legacy CLI](docs/model.md#historical-comparison). V2 adds the six-table warehouse, validation and recovery controls, analytics dashboard, household evaluation and optional orchestration. It also corrects v1 model selection to use training CV. The archived metrics are preserved.
