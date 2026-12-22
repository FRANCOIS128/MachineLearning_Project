.DEFAULT_GOAL := demo
COMPOSE := docker compose
RUN := $(COMPOSE) run --rm -T pipeline
DB := $(COMPOSE) exec -T vista-db psql -X -v ON_ERROR_STOP=1 -U vista -d vista
CLI := $(RUN) python -m src.vista
export VISTA_RELEASE

.PHONY: up image runtime inspect ingest build rebuild check publish run summary restore train dashboard demo down test integration full-test airflow airflow-test airflow-trigger
up:
	$(COMPOSE) up -d --wait vista-db

image:
	docker build -t vista-local-runtime:cpu .

runtime: up
	@docker image inspect vista-local-runtime:cpu >/dev/null 2>&1 || $(MAKE) image

inspect ingest build check publish run summary: runtime
	$(CLI) $@

rebuild: runtime
	$(CLI) run --rebuild

restore: runtime
	@test -n "$(BATCH)" || { echo 'Specify BATCH=<published batch id>'; exit 1; }
	$(CLI) restore --batch-id "$(BATCH)" $(if $(BUILD),--build-id "$(BUILD)")

train: runtime
	$(RUN) python -m src.vista.ml

dashboard: runtime
	$(COMPOSE) up -d --wait dashboard
	@echo "Dashboard available at http://127.0.0.1:$${VISTA_UI_PORT:-8501}"

demo: run
	$(MAKE) train
	$(MAKE) dashboard

test: runtime
	$(RUN) python -m pytest -ra --ignore=tests/test_warehouse.py --ignore=tests/test_snapshot_69f06e1.py

integration: runtime
	@echo "select 'create database vista_test_integration' where not exists (select from pg_database where datname='vista_test_integration')\gexec" | $(DB)
	$(COMPOSE) run --rm -T -e PGDATABASE=vista_test_integration pipeline python -m pytest -ra tests/test_warehouse.py

full-test: runtime
	@echo "select 'create database vista_test_full' where not exists (select from pg_database where datname='vista_test_full')\gexec" | $(DB)
	$(COMPOSE) run --rm -T -e PGDATABASE=vista_test_full -e VISTA_FULL=1 pipeline python -m pytest -ra tests/test_snapshot_69f06e1.py

.PHONY: airflow-image airflow-train-test
airflow-image: runtime
	@docker image inspect vista-local-airflow >/dev/null 2>&1 || docker build -f Dockerfile.airflow -t vista-local-airflow .

airflow: airflow-image
	$(COMPOSE) --profile airflow up -d --wait airflow

# A live scheduler must never pick up tasks from the in-process DAG test.
DAG_TEST := $(COMPOSE) run --rm -T -e AIRFLOW_HOME=/tmp/vista-test \
	-e AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=sqlite:////tmp/vista-test/airflow.db airflow sh -ec

airflow-test: airflow-image
	$(DAG_TEST) 'airflow db migrate && airflow dags test vista_snapshot --conf "{\"rebuild\":true}"'

airflow-train-test: airflow-image
	$(DAG_TEST) 'airflow db migrate && airflow dags test vista_train'

airflow-trigger: airflow
	$(COMPOSE) exec -T airflow airflow dags trigger vista_snapshot --conf '{"release":"$(VISTA_RELEASE)"}'

down:
	$(COMPOSE) --profile "*" down
