# Local validation record

The checkout started clean on `main` at `69f06e1`. This record covers the local 22 December 2026 UTC run. Results below are measurements on one ARM64 Mac with Docker Desktop, including some overlapping test runs. They do not estimate production throughput.

## Input identity and scope

The [SHA-256 manifest](input-sha256.txt) covers six original CSVs, six dictionary PDFs, the cached clean table, course report and archived metric files. Check from the repository root with `shasum -a 256 -c docs/input-sha256.txt`. The [archived dictionaries](../descriptions/) give a collection period of 1 July 2023 to 30 June 2024, data updated 15 May 2025 and metadata updated 17 May 2025. The files identify the extract used here. No claim is made that they match a later catalogue revision.

Release `2023_2024` has batch ID `38cca5a5636385f967700a89fd6b412f4f5cdb5b0b64d2cfa620a52933ebea1a`. Keys below were complete and unique within this batch.

| CSV prefix | Key | Columns | Rows read | Rows committed | Published |
|---|---|---:|---:|---:|---:|
| household | hhid | 28 | 3,239 | 3,239 | 3,239 |
| person | persid | 53 | 8,175 | 8,175 | 8,175 |
| trips | tripid | 65 | 24,457 | 24,457 | 24,457 |
| stops | stopid | 66 | 27,862 | 27,862 | 27,862 |
| journey_to_work | jtwid | 124 | 1,819 | 1,819 | 1,819 |
| journey_to_education | jteid | 124 | 684 | 684 | 684 |
| **Total across six different grains** | | | **66,236** | **66,236** | **66,236** |

- `homeregion_ASGS` counts 22,127 trips for Greater Melbourne residents and 2,330 for Shepparton SA4 residents. It cannot establish where a trip started or ended.
- Of 24,457 linked trips, 22,688 have one stop and 1,769 have more. Trip weights sum to 16,593,774.91 both before and after enrichment. See the [conservation query and EXPLAIN ANALYZE](query-plan.md).
- Hours 24, 25, 26 and 27 occurred 60, 30, 10 and 8 times. The 108 departures retain the survey day and a separate civil hour. All 137 literal `Missing` values in `cumdist` become SQL NULL. Raw JSONB retains the text.
- The model mart retains 24,199 labels including 114 School Bus trips as Public Transport. All 24,199 trip IDs and labels match the v1 cache and v1 raw rebuild. The 258 exclusions are Rideshare Service 86, Motorcycle 44, Running/jogging 39, Taxi 30, Other 28, Mobility Scooter 20, Plane 7 and e-Scooter 4. All remain in analytics.
- For the v1 stratified 80/20 split with seed 42, 4,801 of 4,840 held-out trips shared a household with training. V2 has 0 overlapping households. See [class support, folds and results](model.md).

## Environment and commands

| Layer | Verified versions |
|---|---|
| Native ARM64 | Darwin 25.6.0, Python 3.13.5, pandas 2.3.2, NumPy 2.3.2, SciPy 1.16.2, scikit-learn 1.7.2, XGBoost 3.3.0, SHAP 0.52.0 |
| Compose | Docker Engine 27.5.1, Compose 2.32.4, PostgreSQL 16.16, Linux ARM64, Python 3.12.16, psycopg 3.3.10, dbt Core 1.10.23, dbt-postgres 1.10.2 |
| Container model and UI | pandas 2.3.2, NumPy 2.3.2, SciPy 1.18.1, scikit-learn 1.7.2, xgboost-cpu 3.3.0, Streamlit 1.58.0, Starlette 1.3.1, Uvicorn 0.49.0 |
| Optional scheduler | Airflow 2.11.0, SequentialExecutor and separate SQLite metadata |

V1 began with `python -m pytest -q`. The untouched source from `69f06e1` ran in a separate directory with the provided data and cache. `python -m src.travel_mode.train --feature-set pretrip` produced a byte-identical model comparison CSV. `python -m src.travel_mode.explain --feature-set pretrip` reproduced the SHAP report with `cumdist` first. The historical CLI also supports `--experiment`, `--no-xgb`, `--cv` and `--rebuild`. The original app starts with `streamlit run app/streamlit_app.py`. Use the [isolated v1 commands](model.md#historical-comparison) to protect archived outputs.

## Acceptance evidence

| Status | Check | Observation |
|---|---|---|
| PASS | Original v1 | 9/9 tests in 3.82 s wall time. Pretrip training took 30.16 s and global SHAP 4.43 s. The legacy predictor and local SHAP ran in AppTest. |
| PASS | `make demo` on a new volume | 66.40 s wall time with images available. A fresh Compose project built the six tables, published, trained and passed dashboard health checks on alternate local ports. |
| PASS | First-load stage timings from PostgreSQL | Inspect 0.838 s, COPY ingestion 2.410 s, dbt 5.571 s, Pandas check 1.590 s, publication 0.065 s and summary 0.001 s. These exclude interpreter startup and model fitting. |
| PASS | dbt on actual data | 19 models, 27 passing tests, 0 failures, 0 skipped. See [dbt contracts](../warehouse/models/schema.yml) and [SQL assertions](../warehouse/tests/). |
| PASS | Independent reconciliation | Pandas matched all six sets of IDs, trip weights and stop counts, all four-class labels, regional and purpose/period shares and the most detailed combinations. The full test compares all rows of the mode-share mart across two runs. |
| PASS | `make test` | 16 tests in 17.46 s. Includes a case where CV and test-set rankings disagree, a holdout-label perturbation, training-only preprocessing and a zero-weight rendering check. |
| PASS | `make integration` | 1 multi-stage scenario in 65.86 s on a dedicated PostgreSQL database. Revision, error injection, atomic rollback, recheck rejection, restoration, explicit rebuild and four-model smoke all passed. [Recovery drill](runbook.md#recovery-drill). |
| PASS | `make full-test` | 1 test in 20.82 s. A separate initial empty-database run also passed in 16.48 s. One pandas mixed-type warning in v1 raw CSV loading. Exact trip IDs and labels still matched. |
| PASS | Repeated processing | Duplicate ingestion wrote zero rows. The business summaries and the current build and publication time stayed unchanged. Distinct attempts retain their own timestamps. |
| PASS | Household training | Independent Compose runs matched on all aggregate metrics and every fold after excluding build IDs. Native training took 39.58 s and produced slightly different scores. Both are retained in [model documentation](model.md). |
| PASS | Dashboard | Playwright visited all four views and submitted a hypothetical prediction. Final browser check had zero console errors. AppTest also exercised period, purpose, sample and weighted selections and a matching live model. |
| PASS | Manual Airflow | Scheduler runs finished in 32.07 s and 60.41 s using existing data. The isolated forced-rebuild DAG ran in 15.92 s, passing 27 tests. The separate training DAG took 148.02 s with other jobs active and reproduced the Compose metrics. |
| SKIPPED | Remote GitHub Actions | Workflow written and local test commands exercised. No push, dispatch or remote run. The hosted Python 3.11 and Linux x86_64 combinations were not run here. |
| SKIPPED | Historical profile and all-feature retraining | Archived results remain available. The pretrip run was the historical reference reproduced for comparison. |

**Final local suites** covered 18 passing pytest tests with zero skipped or failed cases across the three explicit Make targets. dbt test counts are separate. Running pytest without a dedicated database deliberately skips the database-dependent suites.

### Failures encountered and resolved

- BuildKit could not fetch anonymous registry metadata. Docker pulled the base image and the local legacy builder completed the build. The [runbook](runbook.md) includes the fallback.
- A first regression compared a pandas string index to an object index. Every value and key matched. Normalising the index representation resolved the check without changing the data.
- An initial Streamlit dependency combination returned HTTP 500 for the favicon. The pinned server dependencies gave HTTP 200 and a clean browser console.
- An in-process Airflow test originally shared a live scheduler metadata database. Two builds ran and the publish gate rejected the unchecked build. The prior publication remained readable. The Make tests now isolate scheduler metadata and the DAG passes the verified build ID from check to publication. Both the forced rebuild and scheduled rerun succeeded afterwards.

## Interpretation limits

The snapshot is a single survey extract. Estimates do not include jackknife variance, confidence intervals or causal effects. Four-class predictions assume planned time and purpose are available. They cannot score modes outside that set. Recall on 72 cycling examples is particularly uncertain. A single group holdout does not test a later release, another population or a new region. The model is a local demonstration with uncalibrated scores. The SQL measurements are warm-cache server timings, and the scheduler is a single-machine demonstration.
