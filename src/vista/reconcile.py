"""Independent checks using the hashed CSV bytes, without reading staging SQL."""
from io import BytesIO

import numpy as np
import pandas as pd
from psycopg import sql

from src.travel_mode.data import categorize_mode, categorize_time
from .snapshot import KEYS, Rejected

MODES = {
    "vehicle driver": "Car", "vehicle passenger": "Car", "walking": "Walking",
    "bicycle": "Cycling", "train": "Public Transport", "tram": "Public Transport",
    "school bus": "Public Transport", "public bus": "Public Transport",
}
TABLES = dict(household="dim_household", person="dim_person", trips="fct_trip",
              stops="fct_stop", journey_to_work="fct_journey_to_work",
              journey_to_education="fct_journey_to_education")


def reconcile(conn, snap, schema):
    def read(source, columns):
        frame = pd.read_csv(BytesIO(snap.content[source]), dtype=str, keep_default_na=False,
                            usecols=lambda c: c.strip().lower() in columns)
        frame.columns = frame.columns.str.strip().str.lower()
        return frame.apply(lambda s: s.str.strip())

    def query(table, cols):
        rows = conn.execute(sql.SQL("select {} from {}.{}").format(
            sql.SQL(cols), sql.Identifier(schema), sql.Identifier(table)))
        return pd.DataFrame(rows.fetchall(), columns=[c.name for c in rows.description])

    def verify(left, right, label):
        if not left.index.equals(right.index) or not np.allclose(
                left.astype(float), right.astype(float), equal_nan=True, rtol=1e-10, atol=1e-8):
            raise Rejected(f"Pandas mismatch: {label}")

    counts = {}
    for source, key in KEYS.items():
        expected = read(source, [key])[key]
        counts[source] = len(expected)
        actual = query(TABLES[source], key)[key]
        if len(actual) != len(expected) or set(actual) != set(expected):
            raise Rejected(f"Pandas mismatch: {source} primary keys")

    trips = read("trips", ["tripid", "trippoststratweight", "linkmode", "homeregion_asgs",
                           "daytype", "starthour", "trippurp"]).set_index("tripid").sort_index()
    trips["weight"] = pd.to_numeric(trips.trippoststratweight)
    trips["travel_mode"] = trips.linkmode.str.lower().map(MODES).fillna("Other")
    trips["home_region"] = trips.homeregion_asgs.replace({"": "Unknown", "Missing": "Unknown"})
    trips["day_type"] = trips.daytype
    trips["trip_purpose"] = trips.trippurp.replace({"": "Unknown", "Missing": "Unknown"})
    trips["time_period"] = pd.to_numeric(trips.starthour).map(categorize_time)
    trips["stops"] = read("stops", ["tripid"]).tripid.value_counts()
    trips["multi"] = trips.stops.gt(1)

    facts = query("fct_trip", "tripid, stop_count, trip_weight, travel_mode").set_index("tripid").sort_index()
    verify(trips.stops, facts.stop_count, "stop count per trip")
    verify(trips.weight, facts.trip_weight, "weight per trip")
    if not trips.travel_mode.equals(facts.travel_mode):
        raise Rejected("Pandas mismatch: mode mapping")
    labels = query("mart_ml_features", "tripid, travel_mode").set_index("tripid").travel_mode.sort_index()
    if not labels.equals(trips.travel_mode[trips.travel_mode != "Other"]):
        raise Rejected("Pandas mismatch: eligible trip IDs or labels")
    legacy = trips.linkmode.map(categorize_mode)
    changes = (legacy + " -> " + trips.travel_mode)[legacy != trips.travel_mode].value_counts().to_dict()

    # Check the two independent cuts used in the analysis, plus the finest grain.
    dims = ["home_region", "day_type", "time_period", "trip_purpose"]
    shares = query("mart_mode_share", "*")
    complexity = query("mart_trip_complexity", "*")
    for keys in (dims[:2], dims[2:], dims):
        def slice_rows(frame):
            mask = frame[dims].notna().eq([d in keys for d in dims]).all(axis=1)
            return frame[mask]

        expected = trips.groupby(keys + ["travel_mode"]).agg(n=("weight", "size"), w=("weight", "sum"))
        sums = expected.groupby(level=keys).transform("sum")
        actual = slice_rows(shares).set_index(keys + ["travel_mode"]).sort_index()
        verify(expected.n, actual.trip_count, "mode counts")
        verify(expected.w, actual.trip_weight, "mode weights")
        verify(100 * expected.n / sums.n, actual.sample_share_pct, "sample shares")
        verify(100 * expected.w / sums.w.replace(0, np.nan), actual.weighted_share_pct, "weighted shares")
        actual = slice_rows(complexity).set_index(keys).sort_index()
        verify(trips.groupby(keys).multi.sum(), actual.multi_stop_trips, "multi-stop counts")
        verify(100 * trips.groupby(keys).multi.mean(), actual.multi_stop_pct, "multi-stop rate")

    return dict(rows=counts, ml_rows=len(labels), v1_label_differences=changes,
                weight=float(trips.weight.sum()), multi_stop=int(trips.multi.sum()))
