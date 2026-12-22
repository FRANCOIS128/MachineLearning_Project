{% macro batch_filter() -%}
    batch_id = '{{ env_var("VISTA_BATCH_ID") | replace("'", "''") }}'
{%- endmacro %}

{# Keep IDs as trimmed text and never turn a blank measurement into zero. #}
{% macro field(name) -%}
    nullif(nullif(btrim(payload ->> '{{ name }}'), ''), 'Missing')
{%- endmacro %}

{% macro stage_journey(source_name, journey_id) %}
select
    batch_id,
    {{ field(journey_id) }} as {{ journey_id }},
    {{ field('hhid') }} as hhid,
    {{ field('persid') }} as persid,
    {{ field('start_stopid') }} as start_stopid,
    {{ field('end_stopid') }} as end_stopid,
    {{ field('main_journey_mode') }} as main_journey_mode,
    {{ field('journey_weight') }}::double precision as journey_weight
from {{ source('raw', source_name) }}
where {{ batch_filter() }}
{% endmacro %}
