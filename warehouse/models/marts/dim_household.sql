select
    *,
    totalvehs::double precision / nullif(hhsize, 0) as veh_per_capita
from {{ ref('stg_household') }}
