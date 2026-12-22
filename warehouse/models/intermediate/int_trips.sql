select
    t.*,
    t.starthour % 24 as clock_hour,
    t.starthour >= 24 as after_midnight,
    case
        when t.starthour between 6 and 9 then 'MorningPeak'
        when t.starthour between 16 and 19 then 'EveningPeak'
        else 'OffPeak'
    end as time_period,
    coalesce(s.stop_count, 0) as stop_count,
    coalesce(s.stop_count, 0) > 1 as is_multi_stop
from {{ ref('stg_trips') }} as t
left join {{ ref('int_stop_counts') }} as s using (batch_id, tripid)
