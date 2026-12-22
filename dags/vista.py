"""Manual, serial snapshot processing. Only small IDs pass through Airflow XCom."""
from datetime import datetime, timedelta, timezone
import json
import subprocess

from airflow import DAG
from airflow.operators.python import PythonOperator


def run_stage(action, **context):
    ti = context["ti"]
    options = context["dag_run"].conf or {}
    args = ["/usr/local/bin/python", "-m", "src.vista", action]
    if action == "inspect":
        if options.get("release"):
            args.extend(["--release", options["release"]])
    else:
        inspected = ti.xcom_pull(task_ids="inspect")
        args.extend(["--release", inspected["release"], "--batch-id", inspected["batch_id"]])
    if action == "build" and options.get("rebuild") is True:
        args.append("--rebuild")
    predecessor = {"check": "build", "publish": "check", "summary": "publish"}
    if action in predecessor:
        version = ti.xcom_pull(task_ids=predecessor[action])
        args.extend(["--build-id", version["build_id"]])
    output = subprocess.check_output(args, text=True, cwd="/project")
    print(output)
    result = json.loads(output.strip().splitlines()[-1])
    return {k: result[k] for k in ("release", "batch_id", "build_id")}


defaults = dict(retries=1, retry_delay=timedelta(seconds=15), execution_timeout=timedelta(minutes=30))
start = datetime(2025, 1, 1, tzinfo=timezone.utc)
with DAG("vista_snapshot", start_date=start, schedule=None, catchup=False, max_active_runs=1,
         default_args=defaults, tags=["vista"]) as snapshot:
    previous = None
    for step in ("inspect", "ingest", "build", "check", "publish", "summary"):
        current = PythonOperator(task_id=step, python_callable=run_stage, op_kwargs={"action": step})
        if previous is not None:
            previous >> current
        previous = current


def fit_model():
    subprocess.run(["/usr/local/bin/python", "-m", "src.vista.ml"], check=True, cwd="/project")


with DAG("vista_train", start_date=start, schedule=None, catchup=False, max_active_runs=1,
         default_args=defaults, tags=["vista"]) as training:
    PythonOperator(task_id="train", python_callable=fit_model)
