with typed as (
    select
        batch_id,
        {{ field('tripid') }} as tripid,
        {{ field('hhid') }} as hhid,
        {{ field('persid') }} as persid,
        {{ field('tripno') }}::integer as tripno,
        {{ field('starthour') }}::integer as starthour,
        {{ field('origpurp1') }} as origpurp1,
        {{ field('destpurp1') }} as destpurp1,
        coalesce({{ field('trippurp') }}, 'Unknown') as trip_purpose,
        {{ field('origlga') }} as origlga,
        {{ field('destlga') }} as destlga,
        {{ field('cumdist') }}::double precision as cumdist,
        {{ field('trippoststratweight') }}::double precision as trip_weight,
        coalesce({{ field('homeregion_asgs') }}, 'Unknown') as home_region,
        {{ field('daytype') }} as day_type,
        payload ->> 'linkmode' as linkmode
    from {{ source('raw', 'trips') }}
    where {{ batch_filter() }}
),

classified as (
    select
        *,
        case lower(btrim(linkmode))
            when 'vehicle driver' then 'Car'
            when 'vehicle passenger' then 'Car'
            when 'walking' then 'Walking'
            when 'bicycle' then 'Cycling'
            when 'train' then 'Public Transport'
            when 'tram' then 'Public Transport'
            when 'public bus' then 'Public Transport'
            when 'school bus' then 'Public Transport'  -- v1 label compatibility
            else 'Other'
        end as travel_mode
    from typed
)

select
    *,
    case
        when travel_mode <> 'Other' then null
        when linkmode is null or lower(btrim(linkmode)) in ('', 'missing')
            then 'Missing linkmode'
        when lower(btrim(linkmode)) in (
            'rideshare service', 'motorcycle', 'running/jogging', 'taxi',
            'other', 'mobility scooter', 'plane', 'e-scooter'
        ) then 'Outside four classes'
        else 'Unmapped linkmode'
    end as exclusion_reason
from classified
