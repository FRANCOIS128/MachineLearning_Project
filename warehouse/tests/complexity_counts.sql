select 1
from {{ ref('mart_trip_complexity') }}
where single_stop_trips + multi_stop_trips <> trip_count
    or stop_count < single_stop_trips + 2 * multi_stop_trips
    or abs(multi_stop_pct - (100.0 * multi_stop_trips / trip_count)) > 1e-8
