-- Reduce to trip grain before touching trip weights.
select batch_id, tripid, count(*) as stop_count
from {{ ref('stg_stops') }}
group by batch_id, tripid
