select
    batch_id,
    {{ field('persid') }} as persid,
    {{ field('hhid') }} as hhid,
    {{ field('sex') }} as sex,
    {{ field('agegroup') }} as agegroup,
    {{ field('relationship') }} as relationship,
    {{ field('carlicence') }} as carlicence,
    {{ field('anywork') }} as anywork
from {{ source('raw', 'person') }}
where {{ batch_filter() }}
