{# Batch is part of every physical key. Nulls are valid only in cube dimensions. #}
{% test grain(model, keys, nullable=[]) %}
select 1
from {{ model }}
group by batch_id, {{ keys | join(', ') }}
having count(*) <> 1 or batch_id is null or not ({{ batch_filter() }})
    {% for key in keys if key not in nullable %}
    or {{ key }} is null
    {% endfor %}
{% endtest %}

{# Require every child to match a parent on the full composite key. #}
{% test belongs_to(model, parent, keys, endpoint=none) %}
select 1
from {{ model }} as child
where not exists (
    select 1 from {{ parent }} as parent
    where child.batch_id = parent.batch_id
    {% for key in keys %}
    and child.{{ key }} = parent.{{ key }}
    {% endfor %}
    {% if endpoint %}
    and child.{{ endpoint }} = parent.stopid
    {% endif %}
)
{% endtest %}
