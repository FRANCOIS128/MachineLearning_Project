-- Reject invalid expansion weights, missing stops and undefined diary hours.
select 1
from {{ ref('fct_trip') }}
where trip_weight is null or trip_weight < 0 or trip_weight >= 'Infinity'::float8
    or starthour is null or starthour not between 0 and 27
    or stop_count < 1 or is_multi_stop is distinct from (stop_count > 1)
    or (travel_mode = 'Other') is distinct from (exclusion_reason is not null)
    or (lower(btrim(linkmode)) = 'school bus' and travel_mode <> 'Public Transport')
    or cumdist < 0 or cumdist >= 'Infinity'::float8
