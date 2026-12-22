with before_join as (
    select count(*) as n, count(distinct tripid) as ids, sum(trip_weight) as weight
    from {{ ref('stg_trips') }}
),
after_join as (
    select
        count(*) as n, count(distinct tripid) as ids,
        sum(trip_weight) as weight, sum(stop_count) as stops
    from {{ ref('fct_trip') }}
)
select 1
from before_join as b cross join after_join as a
where b.n = 0 or b.n <> a.n or b.ids <> a.ids
    or abs(b.weight - a.weight) > 1e-8 + 1e-10 * abs(b.weight)
    or a.stops <> (select count(*) from {{ ref('fct_stop') }})
