"""Export the fitted v2 pipeline as an inference-only binary for the static demo."""

import json
import struct
from pathlib import Path

import joblib

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent / "artifacts/v2/model.joblib"
OUTPUT = HERE / "site/model.bin"


def export(bundle):
    metrics = bundle["metrics"]
    if metrics["smoke"] or metrics["model"] != "XGBoost":
        raise ValueError("Expected a full XGBoost fit")
    pipe = bundle["pipeline"].named_steps
    prep = pipe["preprocess"]
    num = prep.named_transformers_["num"].named_steps
    cat = prep.named_transformers_["cat"].named_steps
    schema = bundle["schema"]
    categories = schema["categorical"]
    encoder = cat["onehot"]
    if (list(schema["numeric"]) != list(prep.transformers_[0][2])
            or list(categories) != list(prep.transformers_[1][2])
            or list(categories.values()) != [list(c) for c in encoder.categories_]
            or encoder.drop != "first" or encoder.handle_unknown != "ignore"):
        raise ValueError("Unsupported preprocessing layout")
    booster = pipe["model"].get_booster()
    learner = json.loads(booster.save_raw(raw_format="json"))["learner"]
    params = learner["learner_model_param"]
    labels = metrics["labels"]
    base = json.loads(params["base_score"])
    if (learner["objective"]["name"] != "multi:softprob"
            or learner["gradient_booster"]["name"] != "gbtree"
            or len(base) != len(labels)
            or int(params["num_feature"]) != len(schema["numeric"]) +
            sum(len(c) - 1 for c in categories.values())):
        raise ValueError("Unsupported classifier layout")

    # Only allowlisted fitted parameters cross the export boundary.
    header = json.dumps({
        "labels": labels, "schema": schema, "base": base,
        "means": num["scale"].mean_.tolist(), "scales": num["scale"].scale_.tolist(),
        "defaults": cat["impute"].statistics_.tolist(),
    }, separators=(",", ":"), allow_nan=False).encode()
    data = bytearray(struct.pack("<4sI", b"VST2", len(header)) + header)

    # Each tree starts with its class and node count. A node stores left child,
    # feature and float32 threshold (leaf score if left=0). Right follows left.
    forest = learner["gradient_booster"]["model"]
    for group, tree in zip(forest["tree_info"], forest["trees"], strict=True):
        if any(tree["split_type"]) or tree["tree_param"]["size_leaf_vector"] != "1":
            raise ValueError("Only numeric splits and scalar leaves are supported")
        data.extend(struct.pack("BB", group, len(tree["left_children"])))
        for left, right, feature, value in zip(
            tree["left_children"], tree["right_children"], tree["split_indices"],
            tree["split_conditions"], strict=True
        ):
            if left != -1 and right != left + 1:
                raise ValueError("Expected adjacent child nodes")
            data.extend(struct.pack("<BBf", max(0, left), feature, value))
    return bytes(data)


if __name__ == "__main__":
    bundle = joblib.load(BUNDLE)
    scores = bundle["metrics"]
    snapshot = json.loads((OUTPUT.parent / "survey.json").read_text(encoding="utf-8"))
    if (scores != json.loads(BUNDLE.with_name("metrics.json").read_text(encoding="utf-8"))
            or snapshot["batch_id"] != scores["batch_id"]
            or any(scores.get(key) != value for key, value in snapshot["metrics"].items())):
        raise ValueError("Export the survey and metrics from this training run first")
    payload = export(bundle)
    OUTPUT.write_bytes(payload)
    print(f"Exported {len(payload):,} bytes of inference parameters")
