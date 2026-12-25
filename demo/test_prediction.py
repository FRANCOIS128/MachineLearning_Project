"""Check the shipped JavaScript against the local trained pipeline on invented inputs."""

import json
import random
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NODE = """
import { loadModel } from './predict.mjs';
import { readFileSync } from 'node:fs';
const { schema, predict } = await loadModel();
const rows = JSON.parse(readFileSync(0, 'utf8'));
console.log(JSON.stringify({ schema, scores: rows.map(predict) }));
"""


def test_browser_scores_match_python():
    bundle = joblib.load(HERE.parent / "artifacts/v2/model.joblib")
    schema = bundle["schema"]
    labels = bundle["metrics"]["labels"]
    rng = random.Random(42)
    rows = []
    for _ in range(1024):
        row = {k: rng.choice(v) for k, v in schema["categorical"].items()}
        for name in ("hhsize", "totalvehs"):
            limits = schema["numeric"][name]
            row[name] = rng.randint(int(limits["min"]), int(limits["max"]))
        rows.append(row)
    result = subprocess.run(
        ["node", "--input-type=module", "-e", NODE],
        cwd=HERE / "site", text=True, input=json.dumps(rows), capture_output=True, check=True,
    )
    js = json.loads(result.stdout)
    assert js["schema"] == schema
    assert all(list(score) == labels for score in js["scores"])
    scores = np.array([list(score.values()) for score in js["scores"]])

    frame = pd.DataFrame(rows)
    frame["veh_per_capita"] = frame.totalvehs / frame.hhsize
    native = bundle["pipeline"].predict_proba(frame[bundle["metrics"]["features"]])
    print(f"{len(rows)} synthetic cases, max absolute error {np.max(np.abs(scores - native)):.9g}")
    np.testing.assert_array_equal(scores.argmax(axis=1), native.argmax(axis=1))
    np.testing.assert_allclose(scores, native, atol=2e-6, rtol=0)


if __name__ == "__main__":
    test_browser_scores_match_python()
