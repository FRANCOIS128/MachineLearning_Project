# Warehouse guide

Start at `vista.mart_mode_share` for mode shares and `vista.mart_trip_complexity` for stop counts. A trip contributes once to a chosen slice. Each mart includes precomputed totals, so **select a single aggregation level before summing anything**.

## Keys and relationships

Every key below starts with `batch_id`. Keep IDs as text, including leading zeros. A build schema contains one batch. The stable `vista` views expose a single published build at a time. Use `vista.current_batch` to identify the active release, batch, processing build and publication time. Include `build_id` if comparing two builds of the same input.

```mermaid
erDiagram
    dim_household ||--o{ dim_person : contains
    dim_person ||--o{ fct_trip : reports
    fct_trip ||--|{ fct_stop : comprises
    dim_person ||--o{ fct_journey_to_work : reports
    dim_person ||--o{ fct_journey_to_education : reports
    fct_stop ||--o{ fct_journey_to_work : begins
    fct_stop ||--o{ fct_journey_to_work : ends
    fct_stop ||--o{ fct_journey_to_education : begins
    fct_stop ||--o{ fct_journey_to_education : ends
```

Trip to person links require matching `hhid` and `persid`. Stops must also match `tripid`. A journey has two separate references into Stops, each checked against the same household and person. Joining a person's journeys directly to their trips could pair every journey with every trip. The two journey models stay separate and contribute no rows to the trip marts.

## dbt lineage

The [project](../warehouse/dbt_project.yml) builds staging and intermediate views, materializes the shared aggregate once and stores the ten serving models as tables. Each source is restricted to the requested batch in staging. The quality mart also counts raw rows in that batch directly.

```mermaid
flowchart LR
    H[raw.household] --> SH[stg_household] --> DH[dim_household]
    P[raw.person] --> SP[stg_person] --> DP[dim_person]
    S[raw.stops] --> SS[stg_stops] --> FS[fct_stop]
    SS --> C[int_stop_counts]
    T[raw.trips] --> ST[stg_trips] --> IT[int_trips]
    C --> IT --> FT[fct_trip]
    W[raw.journey_to_work] --> SW[stg_journey_to_work] --> FW[fct_journey_to_work]
    E[raw.journey_to_education] --> SE[stg_journey_to_education] --> FE[fct_journey_to_education]
    FT --> G[int_trip_groups]
    G --> MS[mart_mode_share]
    G --> TC[mart_trip_complexity]
    DH & DP & FT --> ML[mart_ml_features]
    R[All six raw sources] --> DQ[mart_data_quality]
    DH & DP & FT & FS & FW & FE & ML --> DQ
```

## Grain and denominators

Each raw table stores `batch_id` and `payload`, a JSONB object with lowercase CSV header keys and original string values. For each source below, its raw and staging rows share the grain and ID of the corresponding dimension or fact. The six staging views and six base serving tables have no population filters beyond the selected batch. No denominator applies to these individual records.

| Source → serving table | One row per | Key after batch | Transformation |
|---|---|---|---|
| household → dim_household | Household | hhid | Typed household attributes and vehicles per resident |
| person → dim_person | Person including non-travellers | persid | Profile and household ID |
| trips → fct_trip | Linked trip including Other | tripid | All trip modes, one weight, time classification and stop count |
| stops → fct_stop | Movement to a stop | stopid | Parent trip, respondent, stop number and mode |
| journey_to_work → fct_journey_to_work | Work journey | jtwid | Endpoints, journey mode and journey weight |
| journey_to_education → fct_journey_to_education | Education journey | jteid | Endpoints, journey mode and journey weight |

A **slice** is a combination of `home_region`, `day_type`, `time_period` and `trip_purpose`. The cube computes all 16 grouping sets. Within the three slice-based tables, SQL NULL in a grouping dimension means all values. Missing source regions and purposes become `Unknown`. The source category `Unknown Purpose (at start of day)` remains distinct. Only observed mode rows are stored. A missing mode within a populated group has zero observations. An empty group has no estimate.

| Model | Key after batch | Input, inclusion and denominator |
|---|---|---|
| int_stop_counts | tripid | Count all staged stop rows for each trip with stops |
| int_trips | tripid | Left join counts to every staged trip. A zero count fails validation |
| int_trip_groups | Slice + travel_mode | All trips, aggregated by slice and mode. Store additive counts and trip weights |
| mart_mode_share | Slice + travel_mode | One row per observed mode from int_trip_groups. Divide by all trips or their summed weights in that slice |
| mart_trip_complexity | Slice | Sum int_trip_groups across modes. Divide trips with more than one stop by all sampled trips in that slice |
| mart_data_quality | metric + detail | Counts from the raw sources, all six base serving tables and the eligible ML rows. Each count has its own unit |
| mart_ml_features | tripid | Four eligible modes from fct_trip joined to dim_person and dim_household. One training example per trip, no expansion weight |

### Reading the measures

- `trip_count` is the sample size for a mode in mode share, and the full sample size for a slice in complexity. `trip_weight` is the sum of `trippoststratweight` for that mode. The window in [mart_mode_share.sql](../warehouse/models/marts/mart_mode_share.sql) partitions by batch and slice. `total_trips` and `total_weight` repeat for each observed mode.
- `sample_share_pct = 100 × trip_count / total_trips`. `weighted_share_pct = 100 × trip_weight / total_weight`. A zero denominator yields NULL. Percentages are unrounded. Survey expansion weights give point estimates. No replicate-weight variance or confidence intervals are computed.
- `single_stop_trips` counts one-stop trips. `multi_stop_trips` counts trips with two or more stop rows. `multi_stop_pct` is the sample percentage. `stop_count` counts all movements to stops. Multiple rows can include walking legs and other changes of mode. They do not establish a public transport transfer.
- Quality `row_count` reports raw and serving counts by table, missing distances by trip, missing income groups by household, after-midnight and multi-stop trips, retained ML examples and exclusions by raw mode. Use `fct_trip.exclusion_reason` to distinguish missing, known excluded and unmapped labels.

This query selects region-by-day estimates across all times and purposes. The result is ready for a table or Power BI import. Choose `time_period is not null` instead to break each group down by departure period.

```sql
select home_region, day_type, travel_mode, trip_count, total_trips,
       sample_share_pct, weighted_share_pct,
       weighted_share_pct - sample_share_pct as difference_pp
from vista.mart_mode_share
where home_region is not null and day_type is not null
  and time_period is null and trip_purpose is null
order by home_region, day_type, travel_mode;
```

To reproduce the denominator directly from the trip table, use the same grouping level.

```sql
select home_region, day_type, travel_mode,
       count(*) as trip_count, sum(trip_weight) as mode_weight,
       100.0 * sum(trip_weight) /
           nullif(sum(sum(trip_weight)) over (partition by batch_id, home_region, day_type), 0)
           as weighted_share_pct
from vista.fct_trip
group by batch_id, home_region, day_type, travel_mode
order by home_region, day_type, travel_mode;
```

## Field guide

The page references below refer to the six [local Victorian Government data dictionaries](../descriptions) for 2023–24. The dictionaries list more possible categories than appear in this extract.

| Fields | Definition and handling | Dictionary |
|---|---|---|
| survey_period, hhsize, totalvehs, veh_per_capita | Collection period, usual residents, household vehicles and vehicles divided by household size. A nonpositive household size fails validation | Households pp. 1–2 |
| hhinc_group, dwelltype, owndwell | Household income group, dwelling type and tenure. Blank income becomes NULL | Households pp. 1, 5 |
| sex, agegroup, relationship, carlicence, anywork | Survey categories. Keep `Not applicable` distinct from missing | Persons pp. 1–2 |
| home_region, day_type | `homeregion_ASGS` is residence. `dayType` describes the assigned survey day. The trip values must match the household | Households p. 6, Trips p. 17 |
| origlga, destlga | Local government areas at the origin and destination | Trips pp. 6, 12 |
| starthour, clock_hour, after_midnight | Keep the survey-day hour. Hours 24–27 correspond to 00–03 on the next civil day. Compute hour modulo 24 and flag hours ≥24. Keep the assigned day type | Trips p. 1, Stops p. 5 |
| time_period | MorningPeak for hours 6–9, EveningPeak for 16–19, OffPeak otherwise. This is the project's v1 convention | Derived |
| origpurp1, destpurp1, trip_purpose | Origin and destination purpose codes are separate from the linked trip purpose `trippurp` used for analytics | Trips pp. 4, 10, 14 |
| tripno, cumdist | Trip number on that person's survey day and total distance from VISTADIST network shortest paths. `Missing` becomes NULL. Both support training-fold sensitivity checks | Trips pp. 1, 13 |
| linkmode, travel_mode | Raw assigned overall mode and project grouping below | Trips pp. 13–14 |
| trip_weight | Nonnegative, finite trip expansion weight. Never substitute a stop, journey or ML training weight | Trips p. 16 |
| stopno, mainmode, tripid | Stop number, summary mode to that stop and linked trip | Stops pp. 1, 15–16 |
| start_stopid, end_stopid, main_journey_mode, journey_weight | IDs of the journey endpoints, overall journey mode and its own expansion weight | Both Journey dictionaries pp. 1–2, 24 |

### Four-class crosswalk

[Staging](../warehouse/models/staging/stg_trips.sql) trims and case-folds for classification while preserving `linkmode`. An explicit allowlist prevents a novel label from entering the target by a substring match.

| Raw linkmode | Analytics group | ML treatment |
|---|---|---|
| Vehicle Driver, Vehicle Passenger | Car | Retain |
| Train, Tram, Public Bus, School Bus | Public Transport | Retain. School Bus follows v1's bus rule and remains separately identifiable in the facts |
| Walking | Walking | Retain |
| Bicycle | Cycling | Retain |
| Rideshare Service, Motorcycle, Running/jogging, Taxi, Other, Mobility Scooter, Plane, e-Scooter | Other | Outside four classes |
| Blank, NULL or Missing | Other | Missing linkmode |
| Any new value | Other | Unmapped linkmode. Review before changing the crosswalk |

## Validation

[Model tests](../warehouse/models/schema.yml) enforce batch-scoped grain and full parent keys, including each journey endpoint. [Singular tests](../warehouse/tests) check trip weights and diary hours, household counts, stop-join conservation, class eligibility, share denominators and complexity counts. The weight tolerance is an absolute 1e-8 plus 1e-10 times the pre-join sum. Percentage sums allow 1e-8 percentage points. The independent Python reconciliation compares SQL outputs back to CSV values before publication.
