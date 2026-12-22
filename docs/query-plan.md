# Measuring the regional mode-share query

**Keep the sequential scan.** On the local PostgreSQL 16.16 service, the entire 2023–24 mode-share mart held 1,649 rows. The regional rollup touched 41 shared buffers and returned 18 observed mode rows. Its warm median execution time was **0.096 ms**. An additional index would need building and storing for every snapshot build. The measured server cost gives little reason to add one here.

## Regional weekday and weekend estimates

Run against the published batch after the demo. The two NULL predicates select the all-period, all-purpose rollup. Missing modes in an observed group have zero trips, so the [findings table](findings.md) fills those two cells with zeros.

```sql
explain (analyze, buffers)
select home_region, day_type, travel_mode, trip_count, total_trips,
       sample_share_pct, weighted_share_pct
from vista.mart_mode_share
where home_region is not null and day_type is not null
  and time_period is null and trip_purpose is null
order by home_region, day_type, travel_mode;
```

Remove the first line for the results. The fifth timed execution produced this plan.

```text
Sort  (cost=57.87..57.91 rows=18 width=64) (actual time=0.105..0.106 rows=18 loops=1)
  Sort Key: mart_mode_share.home_region, mart_mode_share.day_type, mart_mode_share.travel_mode
  Sort Method: quicksort  Memory: 26kB
  Buffers: shared hit=41
  ->  Seq Scan on mart_mode_share  (cost=0.00..57.49 rows=18 width=64) (actual time=0.021..0.090 rows=18 loops=1)
        Filter: ((home_region IS NOT NULL) AND (day_type IS NOT NULL) AND (time_period IS NULL) AND (trip_purpose IS NULL))
        Rows Removed by Filter: 1631
        Buffers: shared hit=41
Planning Time: 0.040 ms
Execution Time: 0.123 ms
```

### Measurement scope

The dashboard's [overview query](../app/dashboard.py) also fetches selection options and the overall sample counts for each filter. Its broader predicate `(home_region is null) = (day_type is null)` returned 856 rows, just over half the mart. PostgreSQL estimated eight rows. This underestimation did not cause a spill here. The final run used an in-memory 125 kB quicksort.

Each measurement used one warm-up followed by five consecutive `EXPLAIN (ANALYZE, BUFFERS)` executions in a single read-only transaction. All timings below are PostgreSQL execution times in milliseconds on the same local release, batch `38cca5a56363…`. They exclude planning, result transfer and Streamlit rendering.

| Read | Five measurements (ms) | Median (ms) |
|---|---|---:|
| Regional default cut | 0.096, 0.082, 0.086, 0.115, 0.123 | 0.096 |
| Dashboard overview | 0.323, 0.326, 0.345, 0.326, 0.336 | 0.326 |

Recheck the estimates and I/O if the mart grows or the access pattern changes. A partial index for the default rollup would only serve the narrower query. These measurements do not establish cold-cache latency, concurrent throughput or a speedup over an indexed plan.

## Why the stop join matters

Run this diagnostic on the same publication. The third branch intentionally repeats each trip weight for every matched stop. Use the second branch for trip-level totals.

```sql
select 'Raw trips' as stage, count(*) as rows, count(distinct payload ->> 'tripid') as trips,
       sum((payload ->> 'trippoststratweight')::double precision) as trip_weight
from raw.trips join vista.current_batch using (batch_id)
union all
select 'Published trips', count(*), count(distinct tripid), sum(trip_weight)
from vista.fct_trip
union all
select 'Direct stop join', count(*), count(distinct tripid), sum(trip_weight)
from vista.fct_trip join vista.fct_stop using (batch_id, tripid);
```

| Stage | Rows | Distinct trips | Trip weight |
|---|---:|---:|---:|
| Raw trips | 24,457 | 24,457 | 16,593,774.91 |
| Published trips | 24,457 | 24,457 | 16,593,774.91 |
| Direct stop join | 27,862 | 24,457 | 19,110,861.38 |

The [dbt conservation test](../warehouse/tests/stop_join_conservation.sql) compares the row count, distinct IDs and total weight before and after the join. [Pandas reconciliation](../src/vista/reconcile.py) checks every trip's stop count and weight independently against the input CSVs.
