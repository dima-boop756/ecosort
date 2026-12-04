"""Evidence parity and HTTP integration tests against real Uvicorn processes."""
from contextlib import contextmanager
import csv
from http.client import HTTPConnection
import io
import json
import os
from pathlib import Path
from socket import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from ml.config import CLASSES, DATA, LABELS, RESULTS, ROOT


def artifact(filename):
    return json.loads((RESULTS / filename).read_text(encoding="utf-8"))


@contextmanager
def server(storage, missing_model=False, isolate_history=False):
    with socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    env = {**os.environ, "ECOSORT_STORAGE": str(storage), "PYTHONUTF8": "1"}
    env.pop("ECOSORT_MODEL", None)
    env.pop("ECOSORT_RESULTS", None)
    env.pop("RAILWAY_PROJECT_ID", None)
    env["ECOSORT_ISOLATE_HISTORY"] = "1" if isolate_history else "0"
    if missing_model:
        env["ECOSORT_MODEL"] = str(storage / "absent.joblib")
    base = f"http://127.0.0.1:{port}"
    with (storage / ("missing.log" if missing_model else "server.log")).open("w+", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.main:app", "--port", str(port)],
                                   cwd=ROOT, env=env, stdout=log, stderr=log)
        try:
            for _ in range(80):
                if process.poll() is not None:
                    break
                try:
                    if http(base, "/api/health")[0] == 200:
                        break
                except (OSError, URLError):
                    pass
                time.sleep(0.15)
            else:
                raise RuntimeError("Uvicorn did not become ready")
            if process.poll() is not None:
                log.seek(0)
                raise RuntimeError(log.read())
            yield base
        finally:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                                   capture_output=True, timeout=10, check=False)
                else:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


def http(base, path, method="GET", payload=None, headers=None):
    req = Request(base + path, data=payload, headers=headers or {}, method=method)
    try:
        response = urlopen(req, timeout=12)
    except HTTPError as error:
        response = error
    with response:
        raw = response.read()
        content = json.loads(raw) if response.headers.get_content_type() == "application/json" else raw
        return response.status, content, response.headers


def upload(base, data, filename="photo.jpg", cookie=None):
    boundary = "EcoSortIntegrationBoundary"
    opening = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
               "Content-Type: application/octet-stream\r\n\r\n").encode("utf-8")
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if cookie:
        headers["Cookie"] = cookie
    return http(base, "/api/predict", "POST", opening + data + f"\r\n--{boundary}--\r\n".encode(), headers)


def source(path):
    return (DATA / "dataset-resized" / path).read_bytes()


class Evidence(unittest.TestCase):
    def test_groups_and_exported_metrics(self):
        summary = artifact("dataset_summary.json")
        frame = pd.read_csv(RESULTS / "split_manifest.csv")
        kept = frame[frame.status.eq("retained")]
        self.assertEqual(len(frame), summary["original"])
        self.assertEqual(len(kept), summary["retained"])
        self.assertEqual(int(frame.status.eq("corrupt").sum()), summary["corrupt"])
        self.assertEqual(kept.groupby("group").split.nunique().max(), 1)
        self.assertFalse(kept.sha256.duplicated().any())
        self.assertEqual(kept.split.value_counts().to_dict(), summary["splits"])
        self.assertEqual(frame.label.value_counts().to_dict(), {row["id"]: row["original"] for row in summary["classes"]})

        metrics = artifact("metrics.json")
        freeze = artifact("selection.json")
        predictions = pd.read_csv(RESULTS / "predictions.csv")
        val = pd.read_csv(RESULTS / "validation_predictions.csv")
        report = pd.read_csv(RESULTS / "metrics.csv")
        cells = pd.read_csv(RESULTS / "confusion_matrix.csv")
        experiments = pd.read_csv(RESULTS / "experiments.csv")
        self.assertEqual(len(experiments), len(artifact("experiments.json")["runs"]))
        self.assertEqual(metrics["selected"], freeze["active"])
        self.assertEqual(metrics["model_version"], freeze["model_version"])
        self.assertEqual(set(predictions.path), set(kept.loc[kept.split.eq("test"), "path"]))
        self.assertEqual(set(val.path), set(kept.loc[kept.split.eq("validation"), "path"]))
        for model in metrics["models"]:
            key = model["id"]
            rows = predictions[predictions.model.eq(key)]
            self.assertEqual(len(rows), metrics["test_size"])
            matrix = confusion_matrix(rows.actual, rows.predicted, labels=CLASSES)
            np.testing.assert_array_equal(matrix, model["matrix"])
            self.assertEqual(cells[cells.model.eq(key)]["count"].tolist(), matrix.flatten().tolist())
            self.assertAlmostEqual(accuracy_score(rows.actual, rows.predicted), model["test"]["accuracy"])
            self.assertAlmostEqual(f1_score(rows.actual, rows.predicted, labels=CLASSES, average="macro"), model["test"]["macro_f1"])
            calculated = precision_recall_fscore_support(rows.actual, rows.predicted, labels=CLASSES, zero_division=0)
            for values, column in zip(calculated, ("precision", "recall", "f1", "support")):
                np.testing.assert_allclose(values, [entry[column] for entry in model["classes"]])
            frozen_validation = freeze["selected"][key]
            for partition in ("test", "validation"):
                csv_row = report[report.model.eq(key) & report.split.eq(partition)].iloc[0]
                for metric in ("accuracy", "macro_f1"):
                    self.assertAlmostEqual(float(csv_row[metric]), model[partition][metric])
                    if partition == "validation":
                        self.assertAlmostEqual(frozen_validation[metric], model[partition][metric])
        threshold = metrics["threshold"]
        accepted = val[val.score.ge(threshold["threshold"])]
        self.assertEqual(len(accepted), threshold["accepted"])
        self.assertAlmostEqual(len(accepted) / len(val), threshold["coverage"])
        self.assertAlmostEqual(accuracy_score(accepted.actual, accepted.predicted), threshold["accuracy"])
        errors = artifact("errors.json")
        self.assertGreaterEqual(len(errors), 10)
        observed = pd.concat([predictions[predictions.model.eq(metrics["selected"])], val], ignore_index=True)
        for row in errors:
            item = observed.loc[observed.path.eq(row["path"]) & observed.split.eq(row["split"])].iloc[0]
            self.assertEqual((row["actual"], row["predicted"]), (item.actual, item.predicted))
            self.assertNotEqual(item.actual, item.predicted)
            self.assertTrue((RESULTS / row["image"].lstrip("/")).is_file())
        robust = artifact("robustness.json")
        self.assertEqual(len(robust["examples"]), 18)
        for row in robust["examples"]:
            self.assertEqual(row["hit"], row["prediction"] in row["classes"])
            for item in [*row["sources"], row["image"]]:
                self.assertTrue((RESULTS / item.lstrip("/")).is_file())
        for chart in ("class_distribution.png", "model_comparison.png", "confusion_matrix.png", "error_gallery.png"):
            self.assertGreater((RESULTS / chart).stat().st_size, 1024)

    def test_http_model_journal_restart_and_errors(self):
        predictions = pd.read_csv(RESULTS / "predictions.csv")
        metrics = artifact("metrics.json")
        rows = predictions[predictions.model.eq(metrics["selected"])]
        with TemporaryDirectory(prefix="ecosort-api-") as temp:
            storage = Path(temp)
            with server(storage) as base:
                self.assertTrue(http(base, "/api/health")[1]["model_ready"])
                self.assertEqual([row["id"] for row in http(base, "/api/classes")[1]], list(CLASSES))
                for route, filename in (("metrics", "metrics.json"), ("experiments", "experiments.json")):
                    self.assertEqual(http(base, f"/api/{route}")[1], artifact(filename))
                self.assertEqual(http(base, "/api/dataset")[1]["original"], 2527)
                self.assertEqual(http(base, "/api/errors")[1]["errors"], artifact("errors.json"))

                entries = []
                for label in CLASSES:
                    expected = rows[rows.actual.eq(label) & rows.predicted.eq(label)].iloc[0]
                    code, result, _ = upload(base, source(expected.path), f"Проверка-{label}.JPG")
                    self.assertEqual(code, 201, result)
                    self.assertEqual(result["predicted"], label)
                    self.assertAlmostEqual(result["score"], expected.score, places=7)
                    self.assertEqual(len(result["alternatives"]), 5)
                    self.assertEqual(result["model_version"], metrics["model_version"])
                    entries.append(result)
                review_row = rows[rows.score.lt(metrics["threshold"]["threshold"])].iloc[0]
                _, low, _ = upload(base, source(review_row.path), "needs-review.jpg")
                self.assertTrue(low["needs_review"])
                self.assertAlmostEqual(low["score"], review_row.score, places=7)
                self.assertTrue(http(base, "/api/history?status=needs_review")[1]["items"])

                record = entries[0]
                record_url = "/api/history/" + record["id"]
                url = "/api/history?" + urlencode({"q": "проверка-GLASS", "category": "glass"})
                self.assertEqual(http(base, url)[1]["total"], 1)
                code, image, headers = http(base, record["image"])
                self.assertEqual((code, headers.get_content_type()), (200, "image/jpeg"))
                self.assertTrue(image.startswith(b"\xff\xd8\xff"))
                body = json.dumps({"status": "corrected", "class_id": "plastic"}).encode()
                code, edited, _ = http(base, record_url, "PATCH", body, {"Content-Type": "application/json"})
                self.assertEqual((code, edited["status"], edited["corrected_class"]), (200, "corrected", "plastic"))
                confirmation = json.dumps({"status": "confirmed"}).encode()
                self.assertEqual(http(base, f"/api/history/{entries[1]['id']}", "PATCH",
                                      confirmation, {"Content-Type": "application/json"})[1]["status"], "confirmed")

                code, export, headers = http(base, "/api/history/export?status=corrected&category=plastic")
                lines = list(csv.DictReader(io.StringIO(export.decode("utf-8-sig"))))
                self.assertEqual((code, headers.get_content_type()), (200, "text/csv"))
                self.assertEqual(len(lines), 1)
                self.assertEqual(lines[0]["Исправленный класс"], LABELS["plastic"])
                self.assertEqual(lines[0]["Прогноз"], LABELS["glass"])
                self.assertEqual(upload(base, b"invalid content")[0], 415)
                self.assertEqual(upload(base, b"\x89PNG\r\n\x1a\n" + b"x" * 30, "broken.png")[0], 422)
                self.assertEqual(upload(base, b"x" * (10 * 1024 * 1024 + 1), "large.png")[0], 413)
                connection = HTTPConnection(base.removeprefix("http://"), timeout=5)
                try:
                    connection.putrequest("POST", "/api/predict")
                    connection.putheader("Expect", "100-continue")
                    connection.putheader("Content-Length", str(11 * 1024 * 1024))
                    connection.endheaders()
                    self.assertEqual(connection.getresponse().status, 413)
                finally:
                    connection.close()
                self.assertEqual(http(base, "/api/history")[1]["total"], 7)

            with server(storage) as base:
                self.assertEqual(http(base, record_url)[1]["corrected_class"], "plastic")
                self.assertEqual(http(base, record["image"])[1], image)
                self.assertEqual(http(base, record_url, "DELETE")[0], 204)
                self.assertEqual(http(base, record_url)[0], 404)
                self.assertEqual(http(base, record["image"])[0], 404)

            with server(storage, missing_model=True) as base:
                self.assertFalse(http(base, "/api/health")[1]["model_ready"])
                self.assertEqual(http(base, "/api/ready")[0], 503)
                self.assertEqual(upload(base, source(review_row.path))[0], 503)

    def test_hosted_journals_are_isolated_and_legacy_rows_survive(self):
        photo = (RESULTS / "media/dataset/glass193.webp").read_bytes()
        legacy_id = "ae1fb3db-3729-4f68-92bb-15d8f5f35f11"
        with TemporaryDirectory(prefix="ecosort-hosted-api-") as temp:
            storage = Path(temp)
            connection = sqlite3.connect(storage / "history.sqlite3")
            with connection:
                connection.execute("""
                    CREATE TABLE predictions (
                        id TEXT PRIMARY KEY, created_at TEXT, filename TEXT, filename_search TEXT,
                        predicted TEXT, score REAL, alternatives TEXT, processing_ms REAL,
                        model_version TEXT, status TEXT, corrected_class TEXT, needs_review INTEGER,
                        threshold REAL, image BLOB
                    )
                """)
                connection.execute("""
                    INSERT INTO predictions VALUES (?, '2026-01-01', 'legacy.jpg', 'legacy.jpg', 'glass',
                        0.8, '[]', 50, 'legacy', 'pending', NULL, 0, 0.66, ?)
                """, (legacy_id, photo))
            connection.close()

            with server(storage, isolate_history=True) as base:
                code, record, response = upload(base, photo, "hosted.webp")
                self.assertEqual(code, 201)
                self.assertEqual(response["Cache-Control"], "private, no-store")
                set_cookie = response["Set-Cookie"]
                for option in ("__Host-ecosort-history=", "HttpOnly", "Secure", "SameSite=Lax"):
                    self.assertIn(option, set_cookie)
                owner = {"Cookie": set_cookie.split(";", 1)[0]}
                record_url = "/api/history/" + record["id"]
                code, listing, visitor_response = http(base, "/api/history")
                self.assertEqual((code, listing["total"]), (200, 0))
                visitor = {"Cookie": visitor_response["Set-Cookie"].split(";", 1)[0]}
                self.assertNotEqual(owner, visitor)
                self.assertEqual(http(base, "/api/history", headers=owner)[1]["total"], 1)
                self.assertEqual(http(base, record_url, headers=visitor)[0], 404)
                self.assertEqual(http(base, record["image"], headers=visitor)[0], 404)
                self.assertEqual(http(base, record["image"], headers=owner)[0], 200)
                self.assertEqual(http(base, "/api/history/" + legacy_id, headers=owner)[0], 404)
                self.assertNotIn(record["id"].encode(), http(base, "/api/history/export", headers=visitor)[1])
                self.assertIn(record["id"].encode(), http(base, "/api/history/export", headers=owner)[1])
                self.assertEqual(http(base, record_url, "DELETE", headers=visitor)[0], 404)
                update = json.dumps({"status": "corrected", "class_id": "plastic"}).encode()
                self.assertEqual(http(base, record_url, "PATCH", update,
                                      {**visitor, "Content-Type": "application/json"})[0], 404)
                self.assertEqual(http(base, record_url, "PATCH", update,
                                      {**owner, "Content-Type": "application/json"})[0], 200)

            with server(storage, isolate_history=True) as base:
                self.assertEqual(http(base, record_url, headers=owner)[1]["corrected_class"], "plastic")
            with server(storage) as base:
                self.assertEqual(http(base, "/api/history/" + legacy_id)[0], 200)
                self.assertEqual(http(base, record_url, headers=owner)[0], 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
