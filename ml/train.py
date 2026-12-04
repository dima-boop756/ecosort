"""Run validation-only model selection, then a separate frozen holdout evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .config import CLASSES, DATA, FORMAT_VERSION, MODELS, RESULTS, SEED
from .features import FEATURE_CONFIG, FEATURES, extract_path, ranked, slices
from .prepare import write_json

COMBOS = (("color",), ("color", "texture"), ("color", "shape"), ("color", "texture", "shape"))
SVM_DEFAULT = {"C": 4.0, "gamma": "scale", "class_weight": None}
KNN_DEFAULT = {"n_neighbors": 7, "weights": "distance"}
NAMES = {"dummy": "DummyClassifier", "knn": "KNN", "svm": "SVM"}


def make_pipeline(model, features, params):
    if model == "dummy":
        return Pipeline([("model", DummyClassifier(**params))])
    columns = slices()
    preprocessing = ColumnTransformer(
        [(key, StandardScaler(), columns[key]) for key in features],
        transformer_weights={key: 1 / math.sqrt(FEATURES[key]["dimensions"]) for key in features},
    )
    if model == "knn":
        estimator = KNeighborsClassifier(metric="euclidean", n_jobs=1, **params)
    else:
        estimator = SVC(kernel="rbf", decision_function_shape="ovr", break_ties=True, **params)
    return Pipeline([("features", preprocessing), ("model", estimator)])


def load_partition(results, split, jobs):
    frame = pd.read_csv(results / "split_manifest.csv")
    frame = frame[frame.split.eq(split) & frame.status.eq("retained")].reset_index(drop=True)
    paths = [DATA / "dataset-resized" / rel for rel in frame.path]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        x = np.stack(list(pool.map(extract_path, paths)))
    if x.shape[1] != sum(row["dimensions"] for row in FEATURES.values()) or not np.isfinite(x).all():
        raise RuntimeError("Unexpected feature vector shape or values")
    print(f"{split}: {len(frame)} × {x.shape[1]} features", flush=True)
    return frame, x, frame.label.to_numpy()


def scores(y, predicted):
    return {"accuracy": float(accuracy_score(y, predicted)),
            "macro_f1": float(f1_score(y, predicted, labels=CLASSES, average="macro", zero_division=0))}


def choose_threshold(y, predictions, confidence):
    rows = []
    for step in range(101):
        threshold = step / 100
        auto = confidence >= threshold
        count = int(auto.sum())
        rows.append({"threshold": threshold, "coverage": count / len(y), "accepted": count,
                     "accuracy": float((y[auto] == predictions[auto]).mean()) if count else None})
    chosen = max((item for item in rows if item["coverage"] >= 0.50),
                 key=lambda item: (item["accuracy"], item["coverage"], -item["threshold"]))
    return chosen, [item for i, item in enumerate(rows) if i % 5 == 0 or item == chosen]


def artifact_signature(results):
    hashed = sha256()
    for path in (results / "split_manifest.csv", Path(__file__), Path(__file__).with_name("features.py")):
        hashed.update(path.read_bytes())
    return hashed.hexdigest()


def select(results, models, jobs):
    lock_path = results / "selection.json"
    if lock_path.exists() or (results / "metrics.json").exists():
        raise RuntimeError("Selection is already frozen. Reproduce in new --results and --models directories.")
    _, x_train, y_train = load_partition(results, "train", jobs)
    frame_val, x_val, y_val = load_partition(results, "validation", jobs)
    records = []
    trained = {}
    val_predictions = {}

    def run(stage, model, keys, params):
        pipeline = make_pipeline(model, keys, params)
        pipeline.fit(x_train, y_train)
        labels, values = ranked(pipeline, x_val)
        name = f"E{len(records) + 1:02}"
        row = {"id": name, "stage": stage, "model": model, "features": list(keys), "params": params,
               **scores(y_val, labels[:, 0])}
        records.append(row)
        trained[name] = pipeline
        val_predictions[name] = (labels, values)
        print(f"{name} {stage:<13} {model:<5} F1={row['macro_f1']:.4f}", flush=True)
        return row

    def best(rows):
        return max(rows, key=lambda row: row["macro_f1"])

    baseline = run("baseline", "dummy", (), {"strategy": "most_frequent"})
    feature_choice = {}
    defaults = {"knn": KNN_DEFAULT, "svm": SVM_DEFAULT}
    for model, defaults_for_model in defaults.items():
        feature_choice[model] = best([run("features", model, keys, defaults_for_model) for keys in COMBOS])

    knn_keys = feature_choice["knn"]["features"]
    knn_rows = [feature_choice["knn"]]
    for k, weights in product((3, 7, 13, 21), ("uniform", "distance")):
        params = {"n_neighbors": k, "weights": weights}
        if params != KNN_DEFAULT:
            knn_rows.append(run("parameters", "knn", knn_keys, params))

    svm_keys = feature_choice["svm"]["features"]
    svm_rows = [feature_choice["svm"]]
    for c, gamma in product((1.0, 4.0, 12.0), ("scale", 0.7)):
        params = {"C": c, "gamma": gamma, "class_weight": None}
        if params != SVM_DEFAULT:
            svm_rows.append(run("parameters", "svm", svm_keys, params))
    svm_tuned = best(svm_rows)
    with_weights = run("weights", "svm", svm_keys, {**svm_tuned["params"], "class_weight": "balanced"})
    chosen = {"dummy": baseline, "knn": best(knn_rows), "svm": best([svm_tuned, with_weights])}
    active = best([chosen["svm"], chosen["knn"]])
    val_labels, val_values = val_predictions[active["id"]]
    threshold, curve = choose_threshold(y_val, val_labels[:, 0], val_values[:, 0])
    signature = artifact_signature(results)
    freeze = {
        "seed": SEED, "feature_config": FEATURE_CONFIG, "signature": signature, "model_version": FORMAT_VERSION + "." + signature[:10],
        "selected": chosen, "active": active["model"], "threshold": threshold,
        "threshold_curve": curve, "feature_choices": feature_choice,
        "weights_comparison": [svm_tuned, with_weights], "validation_size": len(y_val),
    }

    predictors = {key: trained[row["id"]] for key, row in chosen.items()}
    models.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipelines": predictors, "signature": signature}, models / "frozen.joblib.candidate", compress=3)
    pd.DataFrame.from_records([{**row, "features": "+".join(row["features"]), "params": json.dumps(row["params"])}
                               for row in records]).to_csv(results / "experiments.csv", index=False)
    write_json(results / "experiments.json", {"runs": records, "feature_names": FEATURES})
    validation_records = predictions(frame_val, val_labels, val_values, "validation", active["model"])
    pd.DataFrame(validation_records).to_csv(results / "validation_predictions.csv", index=False)
    write_json(lock_path, freeze)
    print(f"Frozen before test: {active['model']} {active['id']}, review threshold {threshold['threshold']:.2f}", flush=True)


def predictions(frame, labels, values, split, model):
    return [{"path": row.path, "group": row.group, "actual": row.label, "predicted": str(order[0]),
             "score": float(score[0]), "split": split, "model": model,
             "top3": "|".join(order[:3])}
            for row, order, score in zip(frame.itertuples(), labels, values)]


def evaluate(results, models, jobs):
    from .report import publish_evaluation

    metric_path = results / "metrics.json"
    if metric_path.exists():
        raise RuntimeError("Final test has already been evaluated for this run. Its results are frozen.")
    freeze = json.loads((results / "selection.json").read_text(encoding="utf-8"))
    frozen = joblib.load(models / "frozen.joblib.candidate")
    if freeze["signature"] != artifact_signature(results) or frozen["signature"] != freeze["signature"]:
        raise RuntimeError("Manifest, feature code or model selection changed after freezing")
    pipelines = frozen["pipelines"]
    frame, x_test, y_test = load_partition(results, "test", jobs)
    published = []
    all_predictions = []
    for model, pipeline in pipelines.items():
        order, values = ranked(pipeline, x_test)
        predicted = order[:, 0]
        precision, recall, f1, support = precision_recall_fscore_support(y_test, predicted, labels=CLASSES, zero_division=0)
        classes = [{"class_id": key, "precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
                   for key, p, r, f, n in zip(CLASSES, precision, recall, f1, support)]
        chosen = freeze["selected"][model]
        row = {"id": model, "name": NAMES[model], "params": chosen["params"], "features": chosen["features"],
               "validation": {key: chosen[key] for key in ("accuracy", "macro_f1")},
               "test": {**scores(y_test, predicted), "top3_accuracy": float((order[:, :3] == y_test[:, None]).any(axis=1).mean())},
               "classes": classes, "matrix": confusion_matrix(y_test, predicted, labels=CLASSES).tolist()}
        published.append(row)
        all_predictions.extend(predictions(frame, order, values, "test", model))
        print(f"FINAL {model}: {row['test']}", flush=True)

    active = freeze["active"]
    metrics = {"classes": list(CLASSES), "models": published, "selected": active, "model_version": freeze["model_version"],
               "threshold": freeze["threshold"], "threshold_curve": freeze["threshold_curve"], "seed": SEED,
               "weights_comparison": freeze["weights_comparison"], "test_size": len(y_test),
               "validation_size": freeze["validation_size"]}
    publish_evaluation(results, all_predictions, metrics)
    bundle = {"classifier": pipelines[active], "classes": CLASSES, "feature_config": FEATURE_CONFIG,
              "model": active, "params": freeze["selected"][active]["params"],
              "features": freeze["selected"][active]["features"], "threshold": freeze["threshold"]["threshold"],
              "version": freeze["model_version"], "signature": freeze["signature"]}
    joblib.dump(bundle, models / "ecosort.joblib", compress=3)
    write_json(metric_path, metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("stage", choices=["select", "evaluate"])
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        action = select if args.stage == "select" else evaluate
        action(args.results, args.models, args.jobs)


if __name__ == "__main__":
    main()
