"""Revision and failure drills. All data are invented and live in an isolated test DB."""
import csv
import os
from uuid import uuid4

import pytest

pytest.importorskip("psycopg", reason="Install requirements-v2.txt for warehouse tests")
from src.vista import ml, pipeline
from src.vista.db import connect
from src.vista.snapshot import REQUIRED, Rejected, Snapshot

pytestmark = pytest.mark.skipif(
    not os.getenv("PGDATABASE", "").startswith("vista_test_"),
    reason="Use make integration with a dedicated local vista_test_* database",
)


def write_fixture(folder, release, *, revision=False, error=None):
    """One person per household, five trips, six stops, two independent journeys."""
    rows = {name: [] for name in REQUIRED}
    for i in range(20 + int(revision)):
        hhid, persid = f"H{i:03}", f"P{i:03}"
        person = dict(hhid=hhid, persid=persid)
        geo = dict(homeregion_asgs="West" if i % 2 else "East",
                   daytype="Weekday" if i % 3 else "Weekend")
        rows["household"].append(dict(hhid=hhid, surveyperiod=release, hhsize="1",
                                      totalvehs=i % 3, hhinc_group="Group A", dwelltype="Flat",
                                      owndwell="Renting", **geo))
        rows["person"].append(dict(**person, sex="Unknown", agegroup="25–29",
                                   relationship="Self", carlicence="Yes", anywork="Yes"))
        for j, mode in enumerate(["Vehicle Driver", "Bicycle", "School Bus", "Walking", "Hoverboard"]):
            tripid = f"{persid}T{j}"
            rows["trips"].append(dict(
                **geo, **person, tripid=tripid, tripno=j + 1, starthour=[7, 12, 17, 24, 9][j],
                origpurp1="Home", destpurp1="Work", trippurp="Work" if j < 4 else "Social",
                origlga="A", destlga="B", linkmode=mode, cumdist="Missing" if j == 2 else j,
                trippoststratweight=0 if j == 4 else 17 if i == j == 0 and revision else j + 1))
            for k in range(2 if j == 2 else 1):
                rows["stops"].append(dict(**person, tripid=tripid, stopid=f"{tripid}S{k}",
                                          stopno=j + 1 + k + int(j > 2), mainmode=mode))
        for kind, key in [("work", "jtwid"), ("education", "jteid")]:
            rows["journey_to_" + kind].append(dict(
                **person, **{key: f"J{i}"}, start_stopid=f"{persid}T2S0",
                end_stopid=f"{persid}T2S1", main_journey_mode="School Bus", journey_weight=2))
    if error == "duplicate":
        rows["trips"].append(rows["trips"][0])
    elif error == "orphan":
        rows["stops"][0]["tripid"] = "nonexistent"
    elif error == "period":
        rows["household"][0]["surveyperiod"] = "wrong"
    elif error == "mismatched":
        rows["stops"][0]["hhid"] = "H001"
    for name, entries in rows.items():
        fields = REQUIRED[name].split()
        if error == "missing" and name == "stops":
            fields.remove("stopno")
        with (folder / f"{name}_vista_{release}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(entries)


def published():
    with connect() as conn:
        return conn.execute("""
            select batch_id, build_id, published_at, count(*), count(distinct tripid),
                   sum(trip_weight), sum(stop_count)
            from vista.fct_trip join vista.current_batch using(batch_id)
            group by 1,2,3
        """).fetchone()


def test_atomic_revisions_retries_and_household_smoke(tmp_path, monkeypatch):
    release = "fixture_" + uuid4().hex
    write_fixture(tmp_path, release)
    first = pipeline.execute("run", tmp_path)
    before = published()
    assert before[3:] == (100, 100, 200.0, 120)
    with connect() as conn:
        assert conn.execute("""
            select count(*), count(weighted_share_pct) from vista.mart_mode_share
            where trip_purpose='Social'
        """).fetchone()[1] == 0
        assert conn.execute("""
            select count(*) from vista.fct_trip
            where linkmode='Hoverboard' and exclusion_reason='Unmapped linkmode'
        """).fetchone()[0] == 20
    pipeline.execute("run", tmp_path)
    assert published() == before
    with connect() as conn:
        assert conn.execute("""
            select status, sum(rows_written) from audit.attempts join audit.files using(attempt_id)
            where batch_id=%s and action='ingest' group by attempt_id,status order by attempt_id desc limit 1
        """, (first["batch_id"],)).fetchone() == ("REUSED", 0)

    for issue, action, reason in [
        ("duplicate", "ingest", "duplicate tripid"), ("period", "ingest", "surveyperiod"),
        ("missing", "ingest", "missing columns"), ("orphan", "run", "dbt build failed"),
        ("mismatched", "run", "dbt build failed"),
    ]:
        write_fixture(tmp_path, release, revision=True, error=issue)
        with pytest.raises(Rejected, match=reason):
            pipeline.execute(action, tmp_path)
        assert published() == before

    write_fixture(tmp_path, release, revision=True)
    real_rows = Snapshot.rows

    def interrupt(self, name):
        for row in real_rows(self, name):
            yield row
            if name == "stops":
                raise Rejected("injected COPY interruption")

    with monkeypatch.context() as patch:
        patch.setattr(Snapshot, "rows", interrupt)
        with pytest.raises(Rejected, match="interruption"):
            pipeline.execute("ingest", tmp_path)
    assert published() == before
    second = pipeline.execute("ingest", tmp_path)
    assert second["status"] == "PASS" and second["batch_id"] != first["batch_id"]
    pipeline.execute("build", tmp_path)
    with pytest.raises(Rejected, match="Unverified"):
        pipeline.execute("publish", tmp_path)
    pipeline.execute("check", tmp_path)
    def reject_recheck(*args):
        raise Rejected("injected recheck failure")

    with monkeypatch.context() as patch:
        patch.setattr("src.vista.reconcile.reconcile", reject_recheck)
        with pytest.raises(Rejected, match="recheck failure"):
            pipeline.execute("check", tmp_path)
    with pytest.raises(Rejected, match="Unverified"):
        pipeline.execute("publish", tmp_path)
    assert published() == before
    pipeline.execute("check", tmp_path)
    real_publish = pipeline.publish

    def interrupt_publish(*args):
        real_publish(*args)
        raise Rejected("injected publication interruption")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "publish", interrupt_publish)
        with pytest.raises(Rejected, match="interruption"):
            pipeline.execute("publish", tmp_path)
    assert published() == before
    pipeline.execute("publish", tmp_path)
    after = published()
    assert after[3:] == (105, 105, 226.0, 126)
    audit = pipeline.execute("summary", tmp_path / "offline", batch_id=second["batch_id"])
    assert audit["checks"]["current"]
    pipeline.execute("restore", batch_id=first["batch_id"])
    restored = published()
    assert restored[:2] == before[:2] and restored[3:] == before[3:]
    rebuilt = pipeline.execute("run", tmp_path, rebuild=True)
    assert rebuilt["build_id"] != after[1] and published()[3:] == after[3:]

    bundle = ml.train_model(ml.read_snapshot(), smoke=True)
    assert bundle["metrics"]["split"]["overlap"] == 0
    assert len(bundle["metrics"]["cv"]) == 4
    ml.save_bundle(bundle, tmp_path / "models")
    assert (tmp_path / "models/metrics.json").exists()
