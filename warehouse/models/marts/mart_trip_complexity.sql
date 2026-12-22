select
    batch_id, home_region, day_type, time_period, trip_purpose,
    sum(trip_count)::bigint as trip_count,
    sum(trip_count - multi_stop_trips)::bigint as single_stop_trips,
    sum(multi_stop_trips)::bigint as multi_stop_trips,
    100.0::double precision * sum(multi_stop_trips) / nullif(sum(trip_count), 0) as multi_stop_pct,
    sum(stop_count)::bigint as stop_count
from {{ ref('int_trip_groups') }}
group by batch_id, home_region, day_type, time_period, trip_purpose
