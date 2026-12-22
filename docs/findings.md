# Travel in the 2023–24 VISTA extract

**24,457 trips · 27,862 stop records · 3,239 surveyed households**
Snapshot `69f06e1` · Input batch `38cca5a56363…` · [SQL and measurement notes](query-plan.md)

## How does travel vary by home region and day?

Each cell shows **sample % / survey-weighted %**. The denominator covers every trip by residents in that row, including Other. Weighted shares use each trip's `trippoststratweight` once. The home region identifies where the respondent lives. Origin and destination LGAs describe the trip endpoints.

| Residence and survey day | Trips | Car | Walking | Public transport | Cycling | Other |
|---|---:|---:|---:|---:|---:|---:|
| Greater Melbourne · weekday | 16,184 | 76.01 / 76.18 | 15.48 / 15.34 | 6.23 / 6.51 | 1.30 / 1.06 | 0.98 / 0.91 |
| Greater Melbourne · weekend | 5,943 | 78.92 / 78.89 | 16.12 / 16.28 | 2.27 / 2.61 | 1.38 / 1.06 | 1.31 / 1.16 |
| Shepparton SA4 · weekday | 1,898 | 84.88 / 85.28 | 9.96 / 9.53 | 1.90 / 1.63 | 2.16 / 2.22 | 1.11 / 1.33 |
| Shepparton SA4 · weekend | 432 | 91.20 / 92.31 | 7.87 / 7.32 | 0.00 / 0.00 | 0.93 / 0.37 | 0.00 / 0.00 |

Weighted public transport share in Greater Melbourne fell **3.90 percentage points** from weekdays to weekends. School Bus is included. The largest change from applying weights was **+1.11 points** for weekend car travel in Shepparton SA4. That group had only four cycling trips and no observed public transport or Other trips. Zeros describe this sample. These are descriptive estimates with no uncertainty intervals.

## Where were multi-segment trips most common?

**1,769 trips (7.23%)** had multiple stop records. A record describes movement to a stop, which can include a walk. It need not indicate a public transport transfer.

Among purpose–period groups with at least 100 trips, **off-peak education** had the highest rate (122/528, **23.11%**). **Morning work-related** trips had the highest count (227/1,394, **16.28%**). Evening work-related trips had a higher rate (169/861, **19.63%**). The 100-trip display threshold limits small-cell comparisons and has no effect on the marts.

```sql
select trip_purpose, time_period, multi_stop_trips, trip_count, multi_stop_pct
from vista.mart_trip_complexity
where home_region is null and day_type is null
  and trip_purpose is not null and time_period is not null and trip_count >= 100
order by multi_stop_pct desc;
```

Grouping stops before joining preserved **24,457 distinct trips** and **16,593,774.91** total weight. A direct join also returned 24,457 distinct trips, but repeated weights across 27,862 rows and inflated the total **15.17%**. [Reproduce the join check](query-plan.md#why-the-stop-join-matters).

## How well did the model generalize to unseen households?

XGBoost won five-fold training CV. On **4,935 trips across 546 unseen households**, Macro-F1 was **0.379** and balanced accuracy **0.440**. The historical random-trip baseline scored 0.610 and 0.752. Both the split and the inputs changed. V2 excludes recorded trip distance and trip order.

**Cycling** had the lowest recall at 9/72 (12.5%). The model labelled the remaining cycling trips as car (22), public transport (19) or walking (22). The largest error by volume was car predicted as walking (649). See the [confusion matrix and validation design](model.md) and [saved scores](model-results.json).
