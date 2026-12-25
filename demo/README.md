# Static VISTA demo

[Explore the dashboard](https://vista-travel-analytics.vercel.app/) · [Try the classifier](https://vista-travel-analytics.vercel.app/#predict)

[![VISTA dashboard on the production site](../docs/live-overview.png)](https://vista-travel-analytics.vercel.app/)

Run these commands from the repository root. To preview the existing snapshot, serve only the static directory over HTTP and open `http://127.0.0.1:8080/`. Press Ctrl+C to stop.

```bash
python3 -m http.server 8080 --bind 127.0.0.1 --directory demo/site
```

## Refresh both files

Use Docker Compose and Make for the local warehouse and training. Use a host Python environment with the v2 dependencies and Node.js for the parity test. The local check used Python 3.13.5 and Node.js 20.16.0. No npm packages are needed.

```bash
# Skip environment setup if .venv already has the v2 dependencies.
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-v2.txt

# Skip these two steps if the current build and full model already match.
make run
make train

.venv/bin/python demo/export_data.py
.venv/bin/python demo/export_model.py
.venv/bin/python demo/test_prediction.py
```

Keep the default model directory `artifacts/v2/`. The data exporter checks the published batch and build against `metrics.json` in a read-only transaction on the local PostgreSQL service. If you changed the Compose port, set `PGPORT` to the same value as `VISTA_DB_PORT` for the data export. The default is 55438. The model exporter expects a full XGBoost fit from the same training run. Only load a trusted local joblib bundle.

The test runs the browser scorer in Node.js on 1,024 synthetic inputs. It requires identical winning labels and an absolute score difference of at most 0.000002 against Python. The observed maximum was 0.0000000298. Predictive accuracy is evaluated separately on the household holdout.

## What the browser can read

- `survey.json` is a fixed snapshot of grouped counts, shares, quality checks, file metadata and evaluation scores. Changes in PostgreSQL require a fresh export. It omits individual records, respondent IDs and exact expansion weights. Some cells contain a single trip. Counts and overlapping totals can reveal small groups, and their estimates are unstable.
- `model.bin` contains the feature schema, preprocessing parameters, class labels and fitted trees. Treat these parameters as public to anyone who can access the site. Predictions run in the browser. The scores are uncalibrated.
- Keep the CSVs, database, Python model bundle and working directories outside the served directory. Once exported, the static preview can run with the Compose services stopped.
