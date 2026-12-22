select
    batch_id,
    {{ field('stopid') }} as stopid,
    {{ field('hhid') }} as hhid,
    {{ field('persid') }} as persid,
    {{ field('tripid') }} as tripid,
    {{ field('stopno') }}::integer as stopno,
    {{ field('mainmode') }} as mainmode
from {{ source('raw', 'stops') }}
where {{ batch_filter() }}
