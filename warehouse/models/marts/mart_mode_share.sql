with totals as (
    select
        batch_id, home_region, day_type, time_period, trip_purpose, travel_mode,
        trip_count, trip_weight,
        sum(trip_count) over segment as total_trips,
        sum(trip_weight) over segment as total_weight
    from {{ ref('int_trip_groups') }}
    window segment as (
        partition by batch_id, home_region, day_type, time_period, trip_purpose
    )
)
select
    batch_id, home_region, day_type, time_period, trip_purpose, travel_mode,
    trip_count, trip_weight, total_trips::bigint, total_weight,
    100.0::double precision * trip_count / nullif(total_trips::bigint, 0) as sample_share_pct,
    100.0 * trip_weight / nullif(total_weight, 0) as weighted_share_pct
from totals
