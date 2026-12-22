"""Local regression against the unmodified coursework snapshot only."""
import hashlib
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

pytest.importorskip("psycopg", reason="Install requirements-v2.txt for full verification")
from src.travel_mode import config, data
from src.vista.db import connect
from src.vista.pipeline import execute
from src.vista.snapshot import Snapshot

pytestmark = pytest.mark.skipif(
    os.getenv("VISTA_FULL") != "1" or not os.getenv("PGDATABASE", "").startswith("vista_test_full"),
    reason="Run make full-test with the original 69f06e1 files and a dedicated PostgreSQL test DB",
)


def test_snapshot_keys_labels_totals_and_repeat_publication():
    snap = Snapshot(config.DATASETS_DIR, "2023_2024")
    snap.discover()
    assert snap.batch_id == "38cca5a5636385f967700a89fd6b412f4f5cdb5b0b64d2cfa620a52933ebea1a"
    assert hashlib.sha256(config.CLEAN_DATA_PATH.read_bytes()).hexdigest() == (
        "871fa221ecf4b556271b63435363ad3eb47e463aba70e132761e669fe1352a13"
    )
    snap.validate()
    assert snap.counts == dict(household=3239, person=8175, trips=24457, stops=27862,
                               journey_to_work=1819, journey_to_education=684)
    cache = pd.read_csv(config.CLEAN_DATA_PATH, dtype=str)
    train, test = train_test_split(cache, stratify=cache.travel_mode, random_state=42, test_size=0.2)
    assert (len(test), test.hhid.isin(train.hhid).sum()) == (4840, 4801)
    legacy = cache.set_index("tripid").travel_mode.sort_index()
    assert legacy.index.is_unique
    rebuilt = data.build_from_raw().astype({"tripid": str}).set_index("tripid").travel_mode.sort_index()
    assert legacy.equals(rebuilt)

    def read_results():
        with connect() as conn:
            rows = conn.execute("select tripid, travel_mode from vista.mart_ml_features").fetchall()
            labels = pd.DataFrame(rows, columns=["tripid", "travel_mode"]).set_index("tripid").travel_mode
            assert labels.sort_index().equals(legacy) and len(labels) == 24199
            assert dict(conn.execute("select home_region,count(*) from vista.fct_trip group by 1").fetchall()) == {
                "Greater Melbourne": 22127, "Shepparton SA4": 2330,
            }
            totals = conn.execute("""
                select count(*),count(distinct tripid),sum(stop_count),
                       count(*) filter(where is_multi_stop),count(*) filter(where cumdist is null),
                       count(*) filter(where starthour between 24 and 27),
                       count(*) filter(where exclusion_reason is not null),
                       count(*) filter(where linkmode='School Bus' and travel_mode='Public Transport'),
                       sum(trip_weight)
                from vista.fct_trip
            """).fetchone()
            assert totals[:-1] == (24457, 24457, 27862, 1769, 137, 108, 258, 114)
            assert np.isclose(totals[-1], 16593774.908272, atol=1e-6, rtol=1e-10)
            shares = conn.execute("""
                select * from vista.mart_mode_share order by 1,2,3,4,5,6
            """).fetchall()
            audit = conn.execute("select build_id,published_at from vista.current_batch").fetchone()
            return (totals, shares), audit

    execute("run", release=snap.release, batch_id=snap.batch_id, rebuild=True)
    first, meta1 = read_results()
    execute("run", release=snap.release, batch_id=snap.batch_id)
    again, meta2 = read_results()
    assert first == again
    assert meta1 == meta2
