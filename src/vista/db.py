"""Connection boundary for the dedicated local Compose database and CI service."""
import os

import psycopg


def settings():
    host = os.getenv("PGHOST", "127.0.0.1")
    database = os.getenv("PGDATABASE", "vista")
    if host not in {"127.0.0.1", "localhost", "vista-db"} or not (
        database == "vista" or database.startswith("vista_test_")
    ):
        raise ValueError("Use a dedicated local vista or vista_test_* database")
    return dict(PGHOST=host, PGDATABASE=database, PGPORT=os.getenv("PGPORT", "55438"),
                PGUSER=os.getenv("PGUSER", "vista"),
                PGPASSWORD=os.getenv("PGPASSWORD", "local-vista-demo"))


def connect(**kwargs):
    cfg = settings()
    return psycopg.connect(host=cfg["PGHOST"], dbname=cfg["PGDATABASE"],
                           port=cfg["PGPORT"], user=cfg["PGUSER"],
                           password=cfg["PGPASSWORD"], connect_timeout=6, **kwargs)
