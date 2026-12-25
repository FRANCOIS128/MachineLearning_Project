"""Export published aggregate slices and matching evaluation scores for the static demo."""

import csv
import json
import sys
from math import isclose
from pathlib import Path

from psycopg.rows import dict_row

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / "site/survey.json"
sys.path.insert(0, str(ROOT))

from src.vista.db import connect  # noqa: E402

DIMENSIONS = ("home_region", "day_type", "time_period", "trip_purpose")
METRIC_FIELDS = (
    "model", "features", "labels", "seed", "smoke", "split", "folds", "cv",
    "ablations", "accuracy", "balanced_accuracy", "macro_f1", "confusion_matrix", "per_class",
)


def evaluation(batch_id, build_id):
    scores = json.loads((ROOT / "artifacts/v2/metrics.json").read_text(encoding="utf-8"))
    if scores["smoke"] or (scores["batch_id"], scores["build_id"]) != (batch_id, build_id):
        raise ValueError("Train a full model on the published build before exporting")
    path = ROOT / "artifacts/metrics/pretrip_model_comparison.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        baseline, = (row for row in csv.DictReader(stream) if row["model"] == "XGBoost")
    return (
        {key: scores[key] for key in METRIC_FIELDS},
        {key: float(baseline[key]) for key in ("macro_f1", "balanced_accuracy")},
    )


def export():
    with connect(row_factory=dict_row) as conn:
        conn.execute("set transaction isolation level repeatable read, read only")
        batch, = conn.execute(
            "select batch_id, build_id, release, published_at from vista.current_batch"
        ).fetchall()
        batch_id = batch["batch_id"]
        metrics, legacy = evaluation(batch_id, batch["build_id"])

        def aggregate(query):
            rows = conn.execute(query).fetchall()
            for row in rows:
                if row.pop("batch_id") != batch_id:
                    raise ValueError("Aggregate rows do not match the published batch")
            return rows

        shares = aggregate("""
            select batch_id, home_region, day_type, time_period, trip_purpose,
                   travel_mode, trip_count, trip_weight, total_trips, total_weight,
                   sample_share_pct, weighted_share_pct
            from vista.mart_mode_share
            order by home_region, day_type, time_period, trip_purpose, travel_mode
        """)
        complexity = aggregate("""
            select batch_id, home_region, day_type, time_period, trip_purpose,
                   trip_count, single_stop_trips, multi_stop_trips, multi_stop_pct, stop_count
            from vista.mart_trip_complexity
            order by home_region, day_type, time_period, trip_purpose
        """)
        for rows in (shares, complexity):
            if len({tuple(row[d] is None for d in DIMENSIONS) for row in rows}) != 2 ** len(DIMENSIONS):
                raise ValueError("Missing aggregation levels")
        # A one-trip cell exposes its individual weight. Publish percentages only.
        for row in shares:
            weight, total = row.pop("trip_weight"), row.pop("total_weight")
            pct = row["weighted_share_pct"]
            if not 0 <= weight <= total:
                raise ValueError("Invalid expansion weight")
            if (total == 0 and pct is not None) or (
                total > 0 and (pct is None or not isclose(pct, 100 * weight / total))
            ):
                raise ValueError("Weighted share does not match the published totals")
        files = conn.execute("""
            select source_name, rows_read, rows_written, sha256
            from vista.current_files order by source_name
        """).fetchall()
        quality = aggregate("""
            select batch_id, metric, detail, row_count
            from vista.mart_data_quality order by metric, detail
        """)
        exclusions = aggregate("""
            select batch_id, coalesce(nullif(linkmode, ''), '(blank)') as linkmode,
                   exclusion_reason, count(*) as trips
            from vista.fct_trip where exclusion_reason is not null
            group by batch_id, linkmode, exclusion_reason
            order by trips desc, linkmode, exclusion_reason
        """)
    return {
        "release": batch["release"], "published_at": batch["published_at"].isoformat(),
        "batch_id": batch_id, "shares": shares, "complexity": complexity, "files": files,
        "quality": quality, "exclusions": exclusions, "metrics": metrics, "legacy": legacy,
    }


if __name__ == "__main__":
    payload = json.dumps(export(), separators=(",", ":"), allow_nan=False).encode("utf-8")
    OUTPUT.write_bytes(payload)
    print(f"Exported {len(payload):,} bytes of aggregate survey results")
