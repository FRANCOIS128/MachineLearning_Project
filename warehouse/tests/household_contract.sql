select 1
from {{ ref('dim_household') }}
where hhsize is null or hhsize < 1 or totalvehs < 0
    or day_type is null or day_type not in ('Weekday', 'Weekend')
