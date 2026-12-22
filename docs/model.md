# Predicting travel mode for an unseen household

## Results on the 2023–24 snapshot

The reference run uses the Linux ARM64 Compose environment. XGBoost scored
**0.3788 Macro-F1**, **0.4400 balanced accuracy** and **0.6344 accuracy** on
4,935 trips from 546 previously unseen households. The training partition
contained 19,264 trips from 2,184 households. All five validation folds and
the outer test had zero shared households with their corresponding training
partitions. The [aggregate record](model-results.json) includes the batch hash,
fold support and unrounded scores. It omits the local database build identifier.

Rows are observed modes. The four middle columns are prediction counts.

| Observed | Car | Cycling | Public Transport | Walking | Support | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Car | 2,647 | 160 | 395 | 649 | 3,851 | 68.7% | 86.9% |
| Cycling | 22 | 9 | 19 | 22 | 72 | 12.5% | 4.2% |
| Public Transport | 88 | 17 | 140 | 44 | 289 | 48.4% | 22.5% |
| Walking | 290 | 29 | 69 | 335 | 723 | 46.3% | 31.9% |

Cycling was hardest to recover. Only 9 of 72 recorded cycling trips were correctly
classified. Of the 215 predictions of Cycling, 160 were actually Car. The most
frequent error overall was classifying Car as Walking (649 trips). The model
identified 3,131 trips correctly, fewer than the 3,851 observed Car trips.
Always choosing Car would therefore score higher on raw accuracy while missing
all three minority modes.

| Candidate | Mean training CV Macro-F1 | Fold SD |
|---|---:|---:|
| Majority | 0.2201 | 0.0020 |
| Logistic Regression | 0.3264 | 0.0108 |
| Random Forest | 0.3654 | 0.0068 |
| XGBoost | 0.3725 | 0.0066 |

On the same training folds, XGBoost averaged **0.4880** with recorded distance
added, **0.3748** with trip order added, and **0.4919** with both. These sensitivity
checks used only training households. The larger gain from distance motivates
testing a route estimate available before the mode is chosen.

Two Compose runs matched exactly after excluding build IDs. A separate
[native macOS run](model-macos.json) with the same split and fold supports gave
0.3789 Macro-F1, 0.4408 balanced accuracy and 8/72 cycling hits. The Python,
SciPy and compiled libraries differ. This comparison does not isolate which
difference affected the fits. Use the Compose results for a like-for-like check.

## Prediction contract

The unit is one linked trip with a mode in Car, Cycling, Public Transport or Walking.
SQL retains all modes in `fct_trip` and exposes the four-class subset in
`mart_ml_features`. School Bus stays in Public Transport for compatibility with v1.
The model cannot predict Other. Applying the classifier to trips outside those four
classes forces a choice among the supported modes.

| Inputs | Availability and treatment |
|---|---|
| Household size, vehicles, vehicles per capita, income bracket, dwelling type and tenure | Household profile known at planning time. Prediction derives vehicles per capita from the two counts. |
| Age band, sex, household relationship, licence and work status | Respondent profile. These attributes can encode sensitive differences. No individual decision or fairness claim is supported. |
| Weekday/weekend, departure period, origin and destination purpose | Assumed known as plans. The survey records realised values, so cancellations and changes to those plans are outside this evaluation. Periods follow the survey day. |
| `cumdist` | The Trips dictionary defines the total using VISTADIST network shortest paths. The linked stages can depend on the route taken. A planner may lack this measured distance. |
| `tripno` | Within-person survey-day order. It may be available to a diary app but can be unknown for a standalone request. |

The last two fields enter only the inner-CV sensitivity checks. The serving model uses
an explicit 15-column allowlist. Household, person and trip identifiers are reserved
for grouping, traceability and reconciliation. Recorded modes, derived labels, trip
and travel times, stop details, journey fields and survey weights never enter the
predictor. The form returns uncalibrated class scores.

## Selection and validation

1. Read a single publication and order by text `tripid` using PostgreSQL C collation.
   `GroupShuffleSplit` draws 20% of distinct eligible households with seed 42. Each
   household belongs to one side, so the proportion of trips can differ from 20%.
   The split does not use labels. Missing classes or any household overlap stop the run.
2. On the remaining households, construct five shared `StratifiedGroupKFold` folds
   with shuffling and seed 42. Save support on both sides of every split. In the fold
   summaries, `test` denotes inner validation. Only `split` describes the outer holdout.
3. For each fit, learn numeric medians, scaling, categorical modes and one-hot levels
   from the fitting rows. Unknown categories encode to zeros. Compare majority class,
   balanced Logistic Regression, balanced-subsample Random Forest and XGBoost with
   inverse-frequency sample weights computed within that fit. Class balancing helps
   address the rarity of Cycling. All scores count trips equally. Survey expansion
   weights serve a separate purpose in the descriptive marts.
4. Select the largest arithmetic mean of fold Macro-F1, breaking ties by model name.
   Hold the model family fixed for the three additional training-only comparisons
   using distance, order or both. These comparisons cannot change selection. Refit
   once on the full training partition using only the original allowed features.
5. Score that locked model on the outer holdout once. Macro-F1 averages the four
   class F1 scores. Balanced accuracy averages their recalls. Confusion-matrix rows
   are observed modes, columns are predictions. One survey release and one household
   split provide limited evidence about future years, other regions or rare classes.

Run `make train` after publication. In a local Python environment the equivalent
entry point is `python -m src.vista.ml`. The private `artifacts/v2/model.joblib`
bundle includes the training-only widget schema and evaluation. A matching
`artifacts/v2/metrics.json` contains aggregate results, all fold scores and the
batch and build identifiers. The dashboard checks the build before serving the
bundle. Rebuilding or restoring a different publication requires matching training
output. `--smoke` uses two folds and four trees per ensemble for fixture checks,
writes under `artifacts/v2/smoke/` and is never served by the dashboard.

## Historical comparison

V1 pretrip XGBoost scored 0.6099 Macro-F1 and 0.7517 balanced accuracy on
a stratified random split of trips. On the checked snapshot, 4,801
of 4,840 test trips shared a household with training. The historical `pretrip`
model also uses diary distance and sequence. Both the split and feature contract
changed, so a score difference cannot isolate the effect of household overlap.
The v1 CLI now freezes the winner using training CV before exporting diagnostic
test metrics for all models. The persisted estimator, ranking, CSV and JSON
headlines use the same choice.

To reproduce v1 without replacing the archived figures, scores or models, run
these commands from the project root in the same shell.

```bash
export VISTA_V1_ARTIFACTS=.local-v2/v1-retrained
python -m src.travel_mode.train --feature-set pretrip
python -m src.travel_mode.explain --feature-set pretrip
streamlit run app/streamlit_app.py
```

The archived v1 global SHAP chart averages absolute contributions over model
classes and up to 1,500 sampled rows from the full eligible dataset, including
training rows. The legacy app explains one hypothetical input for its predicted
class. These describe associations in the v1 tree model. They cannot establish
causal effects or explain the v2 holdout scores.
