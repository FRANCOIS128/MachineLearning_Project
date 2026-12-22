select
    batch_id,
    {{ field('hhid') }} as hhid,
    {{ field('surveyperiod') }} as survey_period,
    {{ field('hhsize') }}::integer as hhsize,
    {{ field('totalvehs') }}::integer as totalvehs,
    {{ field('hhinc_group') }} as hhinc_group,
    {{ field('dwelltype') }} as dwelltype,
    {{ field('owndwell') }} as owndwell,
    coalesce({{ field('homeregion_asgs') }}, 'Unknown') as home_region,
    {{ field('daytype') }} as day_type
from {{ source('raw', 'household') }}
where {{ batch_filter() }}
