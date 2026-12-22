{% set tables = {
    'household': 'dim_household',
    'person': 'dim_person',
    'trips': 'fct_trip',
    'stops': 'fct_stop',
    'journey_to_work': 'fct_journey_to_work',
    'journey_to_education': 'fct_journey_to_education'
} %}
{% for raw_name, fact_name in tables.items() %}
select batch_id, 'Raw rows' as metric, '{{ raw_name }}' as detail, count(*) as row_count
from {{ source('raw', raw_name) }}
where {{ batch_filter() }}
group by batch_id
union all
select batch_id, 'Published rows', '{{ fact_name }}', count(*)
from {{ ref(fact_name) }}
group by batch_id
union all
{% endfor %}
select batch_id, 'Missing', 'cumdist', count(*) filter (where cumdist is null)
from {{ ref('fct_trip') }}
group by batch_id
union all
select batch_id, 'Missing', 'hhinc_group', count(*) filter (where hhinc_group is null)
from {{ ref('dim_household') }}
group by batch_id
union all
select batch_id, 'After midnight', 'starthour', count(*) filter (where after_midnight)
from {{ ref('fct_trip') }}
group by batch_id
union all
select batch_id, 'Multiple stops', 'fct_trip', count(*) filter (where is_multi_stop)
from {{ ref('fct_trip') }}
group by batch_id
union all
select batch_id, 'ML retained', 'mart_ml_features', count(*)
from {{ ref('mart_ml_features') }}
group by batch_id
union all
select batch_id, 'ML exclusion', coalesce(nullif(linkmode, ''), '(blank)'), count(*)
from {{ ref('fct_trip') }}
where exclusion_reason is not null
group by batch_id, coalesce(nullif(linkmode, ''), '(blank)')
