# Local operations

This is a static survey. Each load represents a complete release or correction. There is no daily feed. The default path uses Docker Engine, Compose v2 with `up --wait` and Make. Run from the repository root. Allow space for Python packages, PostgreSQL data and retained revisions. The Docker build context excludes the CSVs, report and model artefacts.

## Start and inspect

```bash
make demo
docker compose ps
docker compose exec vista-db psql -U vista -d vista
```

Open [Streamlit](http://127.0.0.1:8501). The development database binds to loopback on 55438 and the app on 8501. The Compose settings use a disposable local demo login. Keep both ports private. No remote database, cloud account or protected credential is needed. Set `VISTA_DB_PORT` or `VISTA_UI_PORT` before starting if the defaults are occupied. `VISTA_MODELS_DIR` overrides the local model output directory. Use a separate directory for each simultaneous Compose project.

```sql
select * from vista.current_batch;
select source_name, rows_read, rows_written, sha256 from vista.current_files;
select action, status, started_at, finished_at, reason, checks
from audit.attempts order by attempt_id desc limit 12;
select batch_id, build_id, status, created_at from audit.builds order by created_at desc;
```

Use `make down` to stop the project. It keeps the named database and scheduler volumes. Run `make image` after changing the dependency file. Source, dbt and dashboard changes use bind mounts. If the builder cannot resolve the base image but Docker can pull it locally, the following fallback worked with the tested Docker 27 installation.

```bash
docker pull python:3.12-slim
DOCKER_BUILDKIT=0 make image
make demo
```

## Staged CLI

```bash
make up
make inspect
make ingest
make build
make check
make publish
make summary
make train
make dashboard
```

`make run` executes the first six processing stages after starting the database. `make demo` adds training and the dashboard. For example, `make run VISTA_RELEASE=2023_2024` selects a release explicitly. A missing or ambiguous selection fails. The CLI expects six UTF-8 CSVs named `<source>_vista_<release>.csv`. The six source names and required fields are in [snapshot.py](../src/vista/snapshot.py). Additional fields survive in the raw payload. Only the household file has an internal survey period. Files with valid names but misleading contents cannot always be identified from headers alone.

For direct development with local Python 3.12, keep the database in Compose. Use a new virtual environment and the local demo settings. On macOS XGBoost also needs an OpenMP runtime.

```bash
make up
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-v2.txt
python -m src.vista run
python -m src.vista.ml
python -m streamlit run app/dashboard.py
```

The local driver accepts loopback or the Compose service name and the dedicated `vista` or `vista_test_*` database names. Leave unrelated `PG*` settings out of the shell. Use `PGPORT` for a non-default host mapping. The CLI accepts `--folder` for another complete release directory. Inside Docker, mount that directory read-only. No command here changes the original survey files.

## What a rerun does

1. **Inspect.** Hash the exact bytes of each file. Validate headers, row widths, candidate keys and release against the household period. A hash of release plus sorted source names and file hashes identifies a batch. A changed byte creates another batch, even for a correction with the same release name.
2. **Ingest.** COPY all six sources as JSONB with string values and lower-case header keys inside one transaction. The same input is reused with zero new inserts. A failed copy rolls back all six writes. A separate audit entry retains file hashes, bytes, parsed rows, committed rows and a safe rejection reason. A count of zero on an unparsed file means no records were parsed in that attempt.
3. **Build.** dbt runs in a fresh schema. It tests composite relationships and conservation before a build becomes eligible for checking. Unsuccessful candidates cannot affect the live views. A changed processing fingerprint requires `make rebuild`, which runs the pipeline with `--rebuild` against the same raw batch. Use it also for dependency changes, which the code fingerprint does not track. Follow with `make train`.
4. **Check.** Pandas reads the CSV bytes independently. It compares six sets of keys, every trip's mode, weight and stop count, four-class membership and regional, purpose/period and detailed aggregates. The audit JSON reports label transitions against the legacy substring mapper. A new value such as an unfamiliar bus label stays in Other until reviewed. The local fixed-snapshot test also joins by trip ID against the actual v1 cache.
5. **Publish.** Only the latest passing check for the selected build permits publication. One transaction replaces all ten serving views and the publication pointer. Reusing the current build keeps its publication timestamp. Dashboard reads use a single read-only repeatable-read transaction. A matching model is required for prediction.
6. **Summarise.** The run prints JSON per stage. A pinned summary can be read without the CSV directory. Use `python -m src.vista summary --batch-id HASH --build-id BUILD` in the Python environment.

Writers use a PostgreSQL advisory lock for the duration of one CLI invocation. A single `run` pins bytes and build through all stages. Separate manual commands rediscover inputs and default to the most recent eligible build of that batch. Use `--batch-id` and `--build-id` to pin stages when appropriate. The next lock holder marks an abandoned writer as failed. Keep the database private and avoid modifying historical schemas directly. Old candidate schemas and audit history consume local storage. There is no automatic pruning or schema migration across incompatible serving contracts.

## Recovery drill

```bash
make integration
docker compose exec vista-db psql -U vista -d vista_test_integration
```

```sql
select attempt_id, action, status, reason
from audit.attempts where status = 'FAIL' order by attempt_id desc limit 12;
select count(*), count(distinct tripid), sum(trip_weight), sum(stop_count)
from vista.fct_trip;
```

[The synthetic fixture](../tests/test_warehouse.py) generates 20 invented households, then adds one and corrects one trip weight. On the first publication, 100 trips have total weight 200 and 120 stop rows. A duplicate key, missing column, wrong survey period, orphan stop and mismatched household all leave those totals readable. The test interrupts COPY, rejects an unchecked candidate, injects a failing recheck and interrupts a publication after replacing the views but before commit. Each failure preserves the old publication. The corrected retry has 105 unique trips, weight 226 and 126 stops. The test restores the earlier batch, then verifies an explicit rebuild of the revision and trains a small grouped model. Failures in this drill are expected assertions in a separate database.

For a real rejected batch, read `audit.attempts.reason`. Correct the source in a separate directory or repair the transformation. Retry the failed stage or repeat `make run`. A new candidate with changed logic needs `make rebuild`. A failed dbt build may leave the unserved raw batch for investigation. Restore a previously published version using the IDs from `audit.builds`, even if the original files are offline.

```bash
# Select the most recently built publication other than the current one.
read BATCH BUILD <<EOF
$(docker compose exec -T vista-db psql -U vista -d vista -At -F ' ' -c "
  select batch_id, build_id from audit.builds
  where status = 'PUBLISHED' and build_id <> (select build_id from vista.current_batch)
  order by created_at desc limit 1")
EOF
test -n "$BATCH" && make restore BATCH="$BATCH" BUILD="$BUILD" && make train
```

Run this only when you intend to switch versions. For a specific target, use the batch and build IDs you selected in the audit query. Omitting `BUILD` selects the newest published build of that batch. Retraining is necessary if the saved model belongs to a different build. Recovery switches the local views only. It is not a backup against loss of the Docker volume.

## Optional Airflow profile

```bash
make airflow
make airflow-trigger VISTA_RELEASE=2023_2024
docker compose exec airflow airflow dags list-runs -d vista_snapshot
docker compose exec airflow airflow dags trigger vista_train
docker compose exec airflow airflow dags list-runs -d vista_train
```

Wait for a successful snapshot before triggering training. The optional container uses Airflow 2.11 in its own virtual environment, a local SQLite metadata volume and SequentialExecutor. There is no web login or automatic schedule. [The DAG](../dags/vista.py) calls the same Python CLI for inspect → ingest → build → check → publish → summary with one retry and a 15-second delay. XCom carries only release and version identifiers. Trigger a forced build with `docker compose exec airflow airflow dags trigger vista_snapshot --conf '{"release":"2023_2024","rebuild":true}'`. `make airflow-test` executes the snapshot tasks against the configured local warehouse and can publish a validated build. The test command forces a new build and uses its own temporary scheduler metadata. Running an in-process DAG test with the live scheduler’s metadata can schedule a task twice. Use the Make target to isolate it. The training DAG runs separately. Run `make airflow-train-test` for an isolated execution of that DAG, which writes the regular local v2 model outputs. Use `docker compose stop airflow` to leave only PostgreSQL and the dashboard running.
