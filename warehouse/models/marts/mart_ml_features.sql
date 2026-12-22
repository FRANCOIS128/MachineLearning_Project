-- IDs are for grouping and reconciliation only. cumdist and tripno are
-- available for the training-only sensitivity analysis.
select
    t.batch_id, t.hhid, t.persid, t.tripid, t.travel_mode,
    h.hhsize, h.totalvehs, h.veh_per_capita, h.hhinc_group, h.dwelltype, h.owndwell,
    p.sex, p.agegroup, p.relationship, p.carlicence, p.anywork,
    t.day_type, t.time_period, t.origpurp1, t.destpurp1,
    t.cumdist, t.tripno
from {{ ref('fct_trip') }} as t
join {{ ref('dim_person') }} as p using (batch_id, hhid, persid)
join {{ ref('dim_household') }} as h using (batch_id, hhid)
where t.exclusion_reason is null
