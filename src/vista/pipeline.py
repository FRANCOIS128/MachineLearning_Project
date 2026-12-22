"""Audited stages shared by local CLI, optional Airflow and integration tests."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

from psycopg import sql
from psycopg.types.json import Jsonb

from .db import connect, settings
from .snapshot import KEYS, Rejected, Snapshot

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "warehouse"
VIEWS = (
    "dim_household", "dim_person", "fct_trip", "fct_stop",
    "fct_journey_to_work", "fct_journey_to_education",
    "mart_mode_share", "mart_trip_complexity", "mart_data_quality", "mart_ml_features",
)
STAGES = ("inspect", "ingest", "build", "check", "publish", "summary")


def bootstrap(conn):
    # Session advisory lock serialises local writers, including the dbt subprocess.
    conn.execute("select pg_advisory_lock(20723, 2602)")
    with conn.transaction():
        conn.execute(Path(__file__).with_name("init.sql").read_text())
        # No other CLI writer can hold this lock. A killed process may have
        # committed a start record without reaching its exception handler.
        conn.execute("""update audit.attempts set status='FAIL', reason='Writer interrupted',
                        finished_at=clock_timestamp() where status='RUNNING'""")
        conn.execute("update audit.builds set status='FAILED' where status='BUILDING'")
        for name in KEYS:
            conn.execute(sql.SQL("""
                create table if not exists raw.{} (
                    batch_id text not null references audit.snapshots, payload jsonb not null
                )
            """).format(sql.Identifier(name)))


def logic_hash():
    digest = hashlib.sha256()
    for folder in (PROJECT, ROOT / "src/vista"):
        for path in sorted(folder.rglob("*")):
            if path.suffix in {".sql", ".yml", ".py"} and not set(path.parts) & {"target", "logs"}:
                if path.name not in {".user.yml", "ml.py"}:
                    digest.update(str(path.relative_to(ROOT)).encode())
                    digest.update(path.read_bytes())
    return digest.hexdigest()


def dbt_build(batch_id, build_id):
    env = dict(os.environ, **settings(), VISTA_BATCH_ID=batch_id, VISTA_BUILD_SCHEMA=build_id,
               DBT_SEND_ANONYMOUS_USAGE_STATS="false", DBT_USE_COLORS="false")
    # Keep transient profiles, compiled SQL and logs away from shared/read-only sources.
    with tempfile.TemporaryDirectory() as temp:
        shutil.copytree(PROJECT, temp, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("target", "logs", ".user.yml"))
        dbt = Path(sys.executable).with_name("dbt")
        result = subprocess.run([str(dbt) if dbt.exists() else "dbt", "build", "--profiles-dir", "."],
                                cwd=temp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=1200)
        report = Path(temp) / "target/run_results.json"
        nodes = json.loads(report.read_text())["results"] if report.exists() else []
        failures = [node["unique_id"] for node in nodes if node["status"] not in {"pass", "success", "skipped"}]
        if result.returncode or not nodes or failures or any(x["status"] == "skipped" for x in nodes):
            # Never print COPY rows, PostgreSQL details or individual field values.
            raise Rejected("dbt build failed: " + (", ".join(failures[:6]) or "check project/profile"))
        return {kind: sum(x["status"] == kind for x in nodes) for kind in ("success", "pass", "skipped")}


def publish(conn, build_id):
    for name in VIEWS:
        conn.execute(sql.SQL("create or replace view vista.{} as select * from {}.{}").format(
            sql.Identifier(name), sql.Identifier(build_id), sql.Identifier(name)))
    conn.execute("update audit.builds set status='PUBLISHED' where build_id=%s", (build_id,))
    conn.execute("""
        insert into audit.publication(build_id) values (%s)
        on conflict (singleton) do update set build_id=excluded.build_id, published_at=clock_timestamp()
        where audit.publication.build_id <> excluded.build_id
    """, (build_id,))


def finish(conn, attempt, snap, build, status, *, wrote=False, reason=None, checks=None):
    conn.execute("""
        update audit.attempts set release=%s,batch_id=%s,build_id=%s,status=%s,reason=%s,
            checks=%s,finished_at=clock_timestamp() where attempt_id=%s
    """, (snap.release, snap.batch_id or None, build, status, reason, Jsonb(checks), attempt))
    for name, sha in snap.hashes.items():
        count = snap.counts.get(name, 0)
        conn.execute("insert into audit.files values (%s,%s,%s,%s,%s,%s)",
                     (attempt, name, sha, len(snap.content[name]), count, count if wrote else 0))


def stage(conn, action, folder, release="", batch_id=None, rebuild=False, build_id=None):
    snap = Snapshot(folder, release)
    attempt = conn.execute("insert into audit.attempts(action) values (%s) returning attempt_id",
                           (action,)).fetchone()[0]
    checks, status, wrote = {}, "PASS", False
    created = None
    try:
        if action == "restore" or (action == "summary" and batch_id):
            if not batch_id:
                raise Rejected("Restore requires --batch-id")
            snap.batch_id = batch_id
        else:
            snap.discover()
            if batch_id and snap.batch_id != batch_id:
                raise Rejected("Input files changed after inspection")
        if action in ("inspect", "ingest"):
            with conn.transaction():
                if action == "inspect":
                    snap.validate()
                else:
                    wrote = snap.load(conn, attempt)
                    if not wrote:
                        status = "REUSED"
                checks = snap.counts
                finish(conn, attempt, snap, None, status, wrote=wrote, checks=checks)
        else:
            snapshot = conn.execute("select release from audit.snapshots where batch_id=%s",
                                    (snap.batch_id,)).fetchone()
            if not snapshot:
                raise Rejected("No matching load. Run ingest first")
            snap.release = snapshot[0]
            row = conn.execute("""
                select build_id,status,logic_hash from audit.builds
                where batch_id=%s and status not in ('BUILDING','FAILED')
                  and (%s::text is null or build_id=%s)
                  and (%s <> 'restore' or status='PUBLISHED')
                order by created_at desc limit 1
            """, (snap.batch_id, build_id, build_id, action)).fetchone()
            if action == "build" and (not row or rebuild):
                build_id = created = "build_" + uuid.uuid4().hex
                conn.execute("insert into audit.builds(build_id,batch_id,logic_hash,status) values (%s,%s,%s,'BUILDING')",
                             (build_id, snap.batch_id, logic_hash()))
                checks = dbt_build(snap.batch_id, build_id)
                with conn.transaction():
                    conn.execute("update audit.builds set status='BUILT' where build_id=%s", (build_id,))
                    finish(conn, attempt, snap, build_id, status, checks=checks)
            else:
                if not row:
                    raise Rejected("No eligible build for this batch")
                build_id, state, fingerprint = row
                if action not in {"restore", "summary"} and fingerprint != logic_hash():
                    raise Rejected("Processing code changed. Run build --rebuild")
                with conn.transaction():
                    if action == "build":
                        status = "REUSED"
                    elif action == "check":
                        from .reconcile import reconcile
                        checks = reconcile(conn, snap, build_id)
                        if state == "BUILT":
                            conn.execute("update audit.builds set status='CHECKED' where build_id=%s", (build_id,))
                    elif action in ("publish", "restore"):
                        latest = conn.execute("""
                            select status from audit.attempts
                            where action='check' and batch_id=%s and build_id=%s
                            order by attempt_id desc limit 1
                        """, (snap.batch_id, build_id)).fetchone()
                        if state not in {"CHECKED", "PUBLISHED"} or latest != ("PASS",):
                            raise Rejected("Unverified build. Run check first")
                        publish(conn, build_id)
                    elif action == "summary":
                        checks = {"state": state, "current": bool(conn.execute(
                            "select 1 from vista.current_batch where build_id=%s", (build_id,)).fetchone())}
                    else:
                        raise Rejected("Unknown action")
                    finish(conn, attempt, snap, build_id, status, checks=checks)
    except Exception as error:
        reason = str(error) if isinstance(error, Rejected) else type(error).__name__
        if created:
            conn.execute("update audit.builds set status='FAILED' where build_id=%s", (created,))
        with conn.transaction():
            finish(conn, attempt, snap, build_id, "FAIL", reason=reason)
        raise Rejected(reason) from None
    return dict(action=action, status=status, release=snap.release, batch_id=snap.batch_id,
                build_id=build_id, checks=checks)


def execute(action, folder=ROOT / "datasets", release="", batch_id=None, rebuild=False, build_id=None):
    with connect(autocommit=True) as conn:
        bootstrap(conn)
        for step in STAGES if action == "run" else [action]:
            result = stage(conn, step, Path(folder), release, batch_id, rebuild, build_id)
            print(json.dumps(result), flush=True)
            batch_id, build_id = result["batch_id"], result["build_id"]
        return result
