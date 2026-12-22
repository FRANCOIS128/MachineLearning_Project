{{ config(materialized='table') }}
-- Materialize the shared cube once. Null in a dimension means all values.
select
    batch_id, home_region, day_type, time_period, trip_purpose, travel_mode,
    count(*) as trip_count,
    sum(trip_weight) as trip_weight,
    sum(stop_count)::bigint as stop_count,
    count(*) filter (where is_multi_stop) as multi_stop_trips
from {{ ref('fct_trip') }}
group by batch_id, travel_mode, cube (home_region, day_type, time_period, trip_purpose)
