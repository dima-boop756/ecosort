"""Transactional SQLite journal. Each image and its metadata share one row."""
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from ml.config import LABELS

STATUSES = {"pending": "Ожидает проверки", "needs_review": "Нужна проверка",
            "confirmed": "Подтверждено", "corrected": "Исправлено"}
FIELDS = ("id, created_at, filename, predicted, score, alternatives, processing_ms, model_version, "
          "status, corrected_class, needs_review, threshold")


class History:
    def __init__(self, storage: Path):
        storage.mkdir(parents=True, exist_ok=True)
        self.database = storage / "history.sqlite3"
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                    filename TEXT NOT NULL, filename_search TEXT NOT NULL,
                    predicted TEXT NOT NULL, score REAL NOT NULL,
                    alternatives TEXT NOT NULL, processing_ms REAL NOT NULL,
                    model_version TEXT NOT NULL, status TEXT NOT NULL
                        CHECK (status IN ('pending', 'confirmed', 'corrected')),
                    corrected_class TEXT, needs_review INTEGER NOT NULL,
                    threshold REAL NOT NULL, image BLOB NOT NULL,
                    CHECK ((status = 'corrected') = (corrected_class IS NOT NULL))
                );
                CREATE INDEX IF NOT EXISTS predictions_created ON predictions(created_at DESC, id DESC);
            """)

    @contextmanager
    def connect(self):
        # Streaming responses may resume on a different worker thread.
        connection = sqlite3.connect(self.database, timeout=10, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def public(row):
        if row is None:
            return None
        item = dict(row)
        item["alternatives"] = json.loads(item["alternatives"])
        item["needs_review"] = bool(item["needs_review"])
        item["image"] = f"/api/history/{item['id']}/image"
        return item

    def add(self, filename, image, predicted, score, alternatives, processing_ms, model_version, threshold):
        item_id = str(uuid4())
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with self.connect() as connection:
            connection.execute("""
                INSERT INTO predictions (id, created_at, filename, filename_search, image, predicted, score, alternatives,
                    processing_ms, model_version, threshold, needs_review, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
            """, (item_id, timestamp, filename, filename.casefold(), image, predicted, score, json.dumps(alternatives),
                  processing_ms, model_version, threshold, int(score < threshold)))
            return self.read(connection, item_id)

    def read(self, connection, item_id):
        row = connection.execute(f"SELECT {FIELDS} FROM predictions WHERE id = ?", (item_id,)).fetchone()
        return self.public(row)

    def get(self, item_id):
        with self.connect() as connection:
            return self.read(connection, item_id)

    def get_image(self, item_id):
        with self.connect() as connection:
            row = connection.execute("SELECT image FROM predictions WHERE id = ?", (item_id,)).fetchone()
            return row["image"] if row else None

    @staticmethod
    def filters(query, category, status):
        terms, values = [], []
        if query:
            query = query.casefold()
            terms.append("(instr(filename_search, ?) > 0 OR instr(id, ?) > 0 OR instr(model_version, ?) > 0"
                         " OR COALESCE(corrected_class, predicted) IN (" + ",".join("?" for _ in LABELS) + "))")
            values.extend([query, query, query, *(key if query in name.casefold() else "" for key, name in LABELS.items())])
        if category:
            terms.append("COALESCE(corrected_class, predicted) = ?")
            values.append(category)
        if status == "needs_review":
            terms.extend(["status = 'pending'", "needs_review = 1"])
        elif status == "pending":
            terms.extend(["status = 'pending'", "needs_review = 0"])
        elif status:
            terms.append("status = ?")
            values.append(status)
        return (" WHERE " + " AND ".join(terms) if terms else ""), values

    def listing(self, query="", category="", status="", limit=24, offset=0):
        where, values = self.filters(query, category, status)
        with self.connect() as connection:
            connection.execute("BEGIN")
            total = connection.execute("SELECT count(*) FROM predictions" + where, values).fetchone()[0]
            items = connection.execute(f"SELECT {FIELDS} FROM predictions{where} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                                       [*values, limit, offset])
            return {"items": [self.public(row) for row in items], "total": total, "limit": limit, "offset": offset}

    def review(self, item_id, status, class_id):
        with self.connect() as connection:
            connection.execute("UPDATE predictions SET status = ?, corrected_class = ? WHERE id = ?",
                               (status, class_id, item_id))
            return self.read(connection, item_id)

    def delete(self, item_id):
        with self.connect() as connection:
            return connection.execute("DELETE FROM predictions WHERE id = ?", (item_id,)).rowcount == 1

    def export(self, query, category, status):
        where, values = self.filters(query, category, status)
        header = ("ID", "Время UTC", "Файл", "Прогноз", "Оценка модели", "Версия", "Статус",
                  "Исправленный класс", "Обработка, мс")
        with self.connect() as connection:
            result = connection.execute(f"SELECT {FIELDS} FROM predictions{where} ORDER BY created_at DESC, id DESC", values)
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            writer.writerow(header)
            yield "\ufeff" + buffer.getvalue()
            for row in result:
                buffer.seek(0)
                buffer.truncate()
                filename = row["filename"]
                if filename.lstrip().startswith(("=", "+", "-", "@")):
                    filename = "'" + filename
                state = "needs_review" if row["needs_review"] and row["status"] == "pending" else row["status"]
                writer.writerow([row["id"], row["created_at"], filename, LABELS[row["predicted"]], row["score"],
                                 row["model_version"], STATUSES[state], LABELS.get(row["corrected_class"], ""),
                                 row["processing_ms"]])
                yield buffer.getvalue()
