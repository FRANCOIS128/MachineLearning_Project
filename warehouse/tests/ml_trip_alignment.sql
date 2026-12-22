with eligible as (
    select batch_id, hhid, persid, tripid, travel_mode
    from {{ ref('fct_trip') }}
    where travel_mode <> 'Other'
)
select 1
from eligible as t
full join {{ ref('mart_ml_features') }} as f using (batch_id, hhid, persid, tripid, travel_mode)
where t.tripid is null or f.tripid is null
