-- Percentages are unrounded. A zero-weight slice has no weighted estimate.
select 1
from {{ ref('mart_mode_share') }}
group by batch_id, home_region, day_type, time_period, trip_purpose
having sum(trip_count) <> min(total_trips) or min(total_trips) <> max(total_trips)
    or abs(sum(trip_weight) - min(total_weight)) > 1e-8 + 1e-10 * min(total_weight)
    or min(total_weight) <> max(total_weight)
    or count(sample_share_pct) <> count(*) or abs(sum(sample_share_pct) - 100) > 1e-8
    or (min(total_weight) = 0 and count(weighted_share_pct) > 0)
    or (min(total_weight) > 0 and (
        count(weighted_share_pct) <> count(*) or abs(sum(weighted_share_pct) - 100) > 1e-8
    ))
