"""Read-only VISTA analytics. Run with streamlit run app/dashboard.py."""

from __future__ import annotations

import pickle
import sys
from html import escape
from pathlib import Path

import pandas as pd
import psycopg
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.vista.db import connect  # noqa: E402

MODES = {
    "Car": "#2366c1",
    "Walking": "#00846b",
    "Public Transport": "#e98931",
    "Cycling": "#8152bf",
    "Other": "#7992aa",
}
PERIODS = {
    "MorningPeak": "Morning peak (06:00–09:59)",
    "EveningPeak": "Evening peak (16:00–19:59)",
    "OffPeak": "Off-peak",
}
PAGES = ["Travel overview", "Trip complexity", "Data quality", "Model evaluation"]


def query(conn, sql):
    cursor = conn.execute(sql)
    return pd.DataFrame(cursor.fetchall(), columns=[col.name for col in cursor.description])


def select_dimension(column, options, all_label, names=None):
    """A null dimension in the SQL grouping sets selects the all-values rollup."""
    return st.selectbox(
        column,
        [None, *options],
        format_func=lambda v: all_label if v is None else (names or {}).get(v, v),
    )


def matching(column, selection):
    return column.isna() if selection is None else column.eq(selection)


def dot(mode):
    return f'<i class="vista-key" style="background:{MODES[mode]}"></i>{escape(mode)}'


def mode_share_row(group, measure):
    """Build one region's bar and its table cells in the same mode order."""
    missing_weight = group.weighted_share_pct.isna().all()
    if missing_weight and measure == "weighted_share_pct":
        return "No group weight", "<td>—</td>" * len(MODES)

    # The mart omits modes with no trips. A zero count is still a defined sample share.
    values = group.set_index("travel_mode")
    segments, cells = [], []
    for mode, color in MODES.items():
        if mode in values.index:
            share = values.at[mode, measure]
            delta = values.at[mode, "delta_pp"]
            count = values.at[mode, "trip_count"]
        else:
            share = delta = count = 0
        label = f"{share:.1f}%" if share >= 12 else ""
        tooltip = f"{mode} · {share:.2f}% · {count:,} sample trips"
        segments.append(
            f'<span title="{tooltip}" style="width:{share}%;background:{color}">{label}</span>'
        )
        diff = "—" if missing_weight else f"{delta:+.2f}"
        cells.append(f'<td title="{tooltip}">{share:.2f}% <small>{diff}</small></td>')
    return "".join(segments), "".join(cells)


def overview(conn):
    shares = query(conn, """
        select home_region, day_type, time_period, trip_purpose, travel_mode,
               trip_count, total_trips, sample_share_pct, weighted_share_pct,
               weighted_share_pct - sample_share_pct as delta_pp
        from vista.mart_mode_share
        where (home_region is null) = (day_type is null)
        order by home_region, day_type
    """)
    left, centre, right = st.columns([1.05, 1, 1.15])
    with left:
        estimate = st.segmented_control(
            "Estimate", ["Survey weighted", "Sample"], default="Survey weighted",
            key="estimate", required=True, width="stretch",
        )
    with centre:
        period = select_dimension("Departure period", sorted(shares.time_period.dropna().unique()),
                                  "All periods", PERIODS)
    with right:
        purpose = select_dimension("Trip purpose", sorted(shares.trip_purpose.dropna().unique()),
                                   "All purposes")

    selected = shares[matching(shares.time_period, period) & matching(shares.trip_purpose, purpose)]
    if selected.empty:
        st.info("No trips match this combination. Select a different period or purpose.")
        return
    n = selected.loc[selected.home_region.isna(), "total_trips"].iloc[0]
    measure = "weighted_share_pct" if estimate == "Survey weighted" else "sample_share_pct"
    chart, table = [], []
    for (region, day), group in selected.groupby(["home_region", "day_type"]):
        trips = group.total_trips.iloc[0]
        ribbon, cells = mode_share_row(group, measure)
        region, day = escape(region), escape(day)
        chart.append(
            f'<strong>{region}</strong><span>{day}</span><small class="n">n = {trips:,}</small>'
            f'<div class="vista-track">{ribbon}</div>'
        )
        table.append(f'<tr><td>{region} · {day}</td>{cells}</tr>')

    legend = "".join(f"<span>{dot(m)}</span>" for m in MODES)
    headers = "".join(f"<th>{escape(m)}</th>" for m in MODES)
    st.html(f"""
        <div class="vista-section">Mode share by home region
            <div class="vista-legend">{legend}</div>
        </div>
        <div class="vista-bars">{"".join(chart)}</div>
    """)
    st.html(f"""
        <div class="vista-section">{n:,} sample trips
            <small>{estimate} share and change from weighting (weighted − sample, percentage points)</small>
        </div>
        <div class="vista-scroll"><table>
            <thead><tr><th>Home region and day</th>{headers}</tr></thead>
            <tbody>{"".join(table)}</tbody>
        </table></div>
    """)
    st.caption(
        "Each row includes every trip in that group. Sample shares use trip counts. Weighted shares "
        "use the group's total trip expansion weight (trippoststratweight). A dash indicates zero "
        "total weight. Small samples can give unstable estimates."
    )
    with st.expander("Read the categories and inspect sample counts"):
        st.write(
            "Home region refers to the traveller's household. The survey day stays fixed for "
            "departures after midnight. Public Transport includes School Bus for continuity with "
            "v1. Other includes all modes outside the four prediction classes, including unknowns."
        )
        detail = selected[selected.home_region.notna()]
        st.dataframe(detail[["home_region", "day_type", "travel_mode", "trip_count",
                             "sample_share_pct", "weighted_share_pct", "delta_pp"]], hide_index=True)


def complexity(conn):
    data = query(conn, """
        select home_region, day_type, time_period, trip_purpose, trip_count, single_stop_trips,
               multi_stop_trips, multi_stop_pct::float8 as multi_stop_pct, stop_count
        from vista.mart_trip_complexity order by multi_stop_pct desc nulls last
    """)
    left, right = st.columns(2)
    with left:
        region = select_dimension("Home region", sorted(data.home_region.dropna().unique()), "All regions")
    with right:
        day = select_dimension("Survey day", sorted(data.day_type.dropna().unique()), "All days")
    rows = data[matching(data.home_region, region) & matching(data.day_type, day)]
    if rows.empty:
        st.info("No trips match this region and day.")
        return

    totals = rows[rows.time_period.isna() & rows.trip_purpose.isna()].iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Sample trips", f"{totals.trip_count:,}")
    b.metric("Single segment", f"{totals.single_stop_trips:,}")
    c.metric("Multiple segments", f"{totals.multi_stop_trips:,}")
    d.metric("Multi-segment share", f"{totals.multi_stop_pct:.2f}%")
    st.caption(
        "A Stop record describes travel from the previous stop to this stop. Two or more records "
        "make a multi-segment trip. These can include walking legs, so a stop need not be a "
        "public transport transfer. Each trip counts once."
    )

    choice = st.segmented_control("Compare sample trips by", ["Purpose", "Departure period", "Both"],
                                  default="Purpose", required=True, key="breakdown")
    selected = rows[(rows.time_period.isna() == (choice == "Purpose")) &
                    (rows.trip_purpose.isna() == (choice == "Departure period"))].copy()
    selected["time_period"] = selected.time_period.replace(PERIODS)
    dims = [c for c in ("trip_purpose", "time_period") if selected[c].notna().any()]
    st.dataframe(
        selected[dims + ["trip_count", "single_stop_trips", "multi_stop_trips", "multi_stop_pct"]],
        column_config={
            "trip_purpose": "Trip purpose", "time_period": "Departure period", "trip_count": "Sample",
            "single_stop_trips": "Single", "multi_stop_trips": "Multiple",
            "multi_stop_pct": st.column_config.ProgressColumn(
                "Multiple / sample", min_value=0, max_value=100, format="%.2f%%", width="medium", color="#2366c1",
            ),
        }, hide_index=True, height="content",
    )
    st.caption("Rows are sorted by multi-segment share. Check sample counts before comparing rates.")


def quality(conn, batch):
    st.subheader("Last successful publication")
    st.text(f"Release     {batch.release}\nPublished   {batch.published_at.isoformat()}\n"
            f"Batch       {batch.batch_id}\nBuild       {batch.build_id}")
    files = query(conn, "select * from vista.current_files order by source_name")
    checks = query(conn, """
        select metric, detail, row_count from vista.mart_data_quality
        where metric not in ('Raw rows', 'ML exclusion') order by metric, detail
    """)
    published = checks[checks.metric == "Published rows"].set_index("detail").row_count
    targets = {"household": "dim_household", "person": "dim_person", "trips": "fct_trip",
               "stops": "fct_stop", "journey_to_work": "fct_journey_to_work",
               "journey_to_education": "fct_journey_to_education"}
    files["Published"] = files.source_name.map(targets).map(published)
    files["Matched"] = files.rows_read.eq(files.rows_written) & files.rows_written.eq(files.Published)
    st.dataframe(files[["source_name", "rows_read", "rows_written", "Published", "Matched", "sha256"]],
                 column_config={"source_name": "Source", "rows_read": "CSV rows",
                                "rows_written": "Loaded", "sha256": "SHA-256"}, hide_index=True)
    left, right = st.columns(2)
    with left:
        st.subheader("Coverage and missing values")
        st.dataframe(checks[checks.metric != "Published rows"], column_config={
            "metric": "Check", "detail": "Field or table", "row_count": "Rows",
        }, hide_index=True)
        st.caption(
            "Income counts households. All other checks count trips. Extended survey hours "
            "remain on the recorded day. Missing distances become SQL NULL."
        )
    with right:
        st.subheader("Outside the four ML classes")
        other = query(conn, """
            select coalesce(nullif(linkmode, ''), '(blank)') as linkmode, exclusion_reason, count(*) as trips
            from vista.fct_trip where exclusion_reason is not null
            group by linkmode, exclusion_reason order by trips desc
        """)
        st.dataframe(other, column_config={
            "linkmode": "Raw link mode", "exclusion_reason": "Exclusion", "trips": "Trips",
        }, hide_index=True)
        st.caption("These trips remain in all-mode analytics as Other. School Bus maps to Public Transport.")


def prediction_form(bundle):
    from src.vista.ml import predict_row

    labels = {
        "hhsize": "Household members", "totalvehs": "Vehicles", "hhinc_group": "Household income",
        "dwelltype": "Dwelling type", "owndwell": "Tenure", "sex": "Sex", "agegroup": "Age group",
        "relationship": "Household relationship", "carlicence": "Car licence", "anywork": "Working",
        "origpurp1": "Origin purpose", "destpurp1": "Destination purpose",
        "time_period": "Departure period", "day_type": "Survey day",
    }
    st.subheader("Predict a trip")
    st.caption("Try a hypothetical journey. Category options come from the training households.")
    # A hypothetical adult commuter. Every option must exist in this training partition.
    example = {
        "agegroup": "30->34", "relationship": "Self", "anywork": "Yes",
        "origpurp1": "At Home", "destpurp1": "Work Related", "time_period": "MorningPeak",
        "day_type": "Weekday", "dwelltype": "Separate House", "carlicence": "Full Licence",
    }
    schema, inputs = bundle["schema"], {}
    with st.form("predict"):
        columns = st.columns(3)
        for index, (field, label) in enumerate(labels.items()):
            with columns[index // 5]:
                if field in schema["numeric"]:
                    spec = schema["numeric"][field]
                    inputs[field] = st.number_input(
                        label, min_value=int(spec["min"]), max_value=int(spec["max"]),
                        value=int(spec["median"]), step=1,
                    )
                else:
                    choices = schema["categorical"][field]
                    default = example.get(field)
                    inputs[field] = st.selectbox(
                        label, choices, index=choices.index(default) if default in choices else 0,
                        format_func=lambda v: PERIODS.get(v, v),
                    )
        submitted = st.form_submit_button("Predict travel mode", type="primary")
    if submitted:
        scores = predict_row(bundle, inputs)
        st.success(f"Predicted mode · {max(scores, key=scores.get)}")
        for col, (mode, score) in zip(st.columns(len(scores)), scores.items()):
            col.metric(mode, f"{score:.1%}")
        st.caption("These model scores are uncalibrated. Survey weights play no role in prediction.")


def show_historical_scores():
    history = ROOT / "artifacts/metrics/pretrip_model_comparison.csv"
    if not history.exists():
        return
    scores = pd.read_csv(history).set_index("model")
    if "XGBoost" not in scores.index:
        return
    ref = scores.loc["XGBoost"]
    st.write(
        f"Historical v1 pretrip XGBoost achieved **{ref.macro_f1:.3f} Macro-F1** and "
        f"**{ref.balanced_accuracy:.3f} balanced accuracy**. Its random trip split let "
        "households appear on both sides and used recorded distance and trip order. "
        "The two evaluations answer different questions."
    )


def evaluation(batch):
    from src.vista.ml import load_bundle

    try:
        bundle = load_bundle(batch.build_id)
    except (OSError, ValueError, pickle.UnpicklingError, EOFError, AttributeError, KeyError, ImportError):
        st.error("The local model file could not be read. Run `make train` to regenerate it.")
        return
    if bundle is None:
        st.info("No full model matches this publication. Run `make train` and refresh this page.")
        return
    metrics = bundle["metrics"]
    if metrics["batch_id"] != batch.batch_id:
        st.error("The local model was trained on another batch. Run `make train` for this release.")
        return
    show_model_scores(metrics)
    prediction_form(bundle)


def show_model_scores(metrics):
    split = metrics["split"]
    st.subheader(f"{metrics['model']} on unseen households")
    st.caption(
        f"GroupShuffleSplit by household, seed {metrics['seed']}. "
        f"{split['train_households']:,} training and {split['test_households']:,} test households "
        f"with {split['overlap']} in common. Selection used {len(metrics['folds'])}-fold "
        "StratifiedGroupKFold on training households only. Class balancing in training is separate "
        "from the survey weights used in Travel overview."
    )
    a, b, c, d = st.columns(4)
    a.metric("Holdout trips", f"{split['test_trips']:,}")
    b.metric("Macro-F1", f"{metrics['macro_f1']:.3f}")
    c.metric("Balanced accuracy", f"{metrics['balanced_accuracy']:.3f}")
    d.metric("Accuracy", f"{metrics['accuracy']:.3f}")

    show_historical_scores()
    st.subheader("Per-class performance")
    scores = pd.DataFrame.from_dict(metrics["per_class"], orient="index")
    st.dataframe(scores.round(3), width="stretch")
    st.subheader("Confusion matrix")
    st.caption("Rows show the recorded mode. Columns show predicted modes. Entries count holdout trips.")
    st.dataframe(pd.DataFrame(metrics["confusion_matrix"], index=metrics["labels"],
                              columns=metrics["labels"]), width="stretch")
    with st.expander("Training-fold model selection and sensitivity checks"):
        st.write("Macro-F1 across training folds. Only the first comparison selects a model.")
        for key in ["cv", "ablations"]:
            table = pd.DataFrame.from_dict(metrics[key], orient="index")[["mean", "std"]]
            st.dataframe(table.round(4), width="stretch")


def main():
    st.set_page_config(page_title="VISTA · Travel analytics", layout="wide")
    st.html(Path(__file__).with_name("dashboard.css"))
    with connect() as conn:
        conn.execute("set transaction isolation level repeatable read, read only")
        meta = query(conn, "select * from vista.current_batch")
        if meta.empty:
            st.info("No release has been published. Run `make demo` to build and validate one.")
            return
        batch = meta.iloc[0]
        release = escape(batch.release.replace("_", "–"))
        st.html(f"""
            <div class="vista-brand">
              <strong>VISTA</strong><span>Travel analytics</span>
              <small>Victorian Integrated Survey of Travel and Activity &nbsp; {release}</small>
            </div>
        """)
        page = st.segmented_control("Explore", PAGES, default=PAGES[0], required=True,
                                    key="navigation", label_visibility="collapsed")
        if page == PAGES[0]:
            overview(conn)
        elif page == PAGES[1]:
            complexity(conn)
        elif page == PAGES[2]:
            quality(conn, batch)
    if page == PAGES[3]:
        evaluation(batch)


if __name__ == "__main__":
    try:
        main()
    except psycopg.Error:
        st.error("Could not read the published warehouse. Run `make demo` and check the database service.")
