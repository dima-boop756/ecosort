"""Single-origin FastAPI server for the classifier, evidence and SQLite journal."""
from contextlib import asynccontextmanager
from hashlib import sha256
import io
import json
import logging
import os
from pathlib import Path
import re
from secrets import token_urlsafe
from time import perf_counter
from typing import Annotated, Literal
from uuid import UUID

import joblib
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders

from ml.config import CLASSES, COLORS, DATA, LABELS, MODELS, RESULTS as RESULTS_DIR, ROOT
from ml.features import FEATURE_CONFIG, extract, ranked
from .history import History, LOCAL_OWNER, STATUSES

LOG = logging.getLogger("ecosort")
MAX_BYTES = 10 * 1024 * 1024
MAX_MULTIPART_BYTES = MAX_BYTES + 128 * 1024
MAX_PIXELS = 24_000_000
DIST = ROOT / "frontend" / "dist"
RESULTS = Path(os.getenv("ECOSORT_RESULTS", str(RESULTS_DIR)))
STORAGE = Path(os.getenv("ECOSORT_STORAGE", str(DATA / "runtime")))
MODEL_PATH = Path(os.getenv("ECOSORT_MODEL", str(MODELS / "ecosort.joblib")))
LARGE = "Файл превышает 10 МБ. Выберите фотографию меньшего размера."
HISTORY_COOKIE = "__Host-ecosort-history"


class IsolatedHistory:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        if path not in {"/api/predict", "/api/history"} and not path.startswith("/api/history/"):
            await self.app(scope, receive, send)
            return

        cookie = Request(scope).cookies.get(HISTORY_COOKIE, "")
        new_session = re.fullmatch(r"[A-Za-z0-9_-]{43}", cookie) is None
        if new_session:
            cookie = token_urlsafe(32)
        scope.setdefault("state", {})["history_owner"] = sha256(cookie.encode("ascii")).hexdigest()

        async def send_private(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "private, no-store"
                if new_session:
                    headers.append("Set-Cookie", f"{HISTORY_COOKIE}={cookie}; Max-Age=31536000; Path=/; Secure; HttpOnly; SameSite=Lax")
            await send(message)

        await self.app(scope, receive, send_private)


class LimitImageUpload:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/api/predict":
            await self.app(scope, receive, send)
            return

        header = dict(scope["headers"]).get(b"content-length", b"")
        if header.isdigit() and int(header) > MAX_MULTIPART_BYTES:
            await JSONResponse({"detail": LARGE}, status_code=413)(scope, receive, send)
            return
        parts = []
        total = 0
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunk = event.get("body", b"")
            total += len(chunk)
            if total > MAX_MULTIPART_BYTES:
                await JSONResponse({"detail": LARGE}, status_code=413)(scope, receive, send)
                return
            if chunk:
                parts.append(chunk)
            if not event.get("more_body", False):
                break
        pending = iter(parts)

        async def replay():
            part = next(pending, None)
            if part is not None:
                return {"type": "http.request", "body": part, "more_body": True}
            return {"type": "http.request", "body": b"", "more_body": False}

        await self.app(scope, replay, send)


@asynccontextmanager
async def lifespan(app):
    app.state.history = History(STORAGE)
    app.state.bundle = None
    if MODEL_PATH.is_file():
        try:
            bundle = joblib.load(MODEL_PATH)
            if bundle["feature_config"] != FEATURE_CONFIG or tuple(bundle["classes"]) != CLASSES:
                raise ValueError("Model metadata differs from the current feature contract")
            app.state.bundle = bundle
        except Exception:
            LOG.exception("Cannot load the configured model artifact")
    yield


app = FastAPI(title="ЭкоСорт API", version="1.0", lifespan=lifespan)
app.add_middleware(LimitImageUpload)
if os.getenv("ECOSORT_ISOLATE_HISTORY") == "1" or os.getenv("RAILWAY_PROJECT_ID"):
    app.add_middleware(IsolatedHistory)


def history_owner(request: Request) -> str:
    return getattr(request.state, "history_owner", LOCAL_OWNER)


def artifact(name: str):
    try:
        return json.loads((RESULTS / name).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "Данные исследования недоступны. Запустите подготовку данных или обучение.") from exc


def read_image(content):
    jpeg = content.startswith(b"\xff\xd8\xff")
    png = content.startswith(b"\x89PNG\r\n\x1a\n")
    webp = content.startswith(b"RIFF") and content[8:12] == b"WEBP"
    if not (jpeg or png or webp):
        raise HTTPException(415, "Формат файла не распознан. Загрузите JPEG, PNG или WebP.")
    if len(content) > MAX_BYTES:
        raise HTTPException(413, LARGE)
    try:
        with Image.open(io.BytesIO(content), formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Фотография превышает 24 мегапикселя.")
            if getattr(image, "n_frames", 1) != 1:
                raise HTTPException(415, "Загрузите отдельную фотографию без анимации.")
            image.verify()
        with Image.open(io.BytesIO(content), formats=["JPEG", "PNG", "WEBP"]) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Фотография превышает 24 мегапикселя.") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(422, "Фотография повреждена. Выберите другой файл.") from exc


def clean_filename(filename):
    basename = (filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    return "".join(char for char in basename if char.isprintable()).strip()[:160] or "Фото"


def classify(bundle, history, filename, content, *, owner):
    if len(content) > MAX_BYTES:
        raise HTTPException(413, LARGE)
    start = perf_counter()
    image = read_image(content)
    labels, values = ranked(bundle["classifier"], extract(image)[None, :])
    elapsed = round((perf_counter() - start) * 1000, 1)
    alternatives = [{"class_id": str(label), "score": float(value)} for label, value in zip(labels[0][1:], values[0][1:])]
    image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=90)
    return history.add(clean_filename(filename), output.getvalue(), str(labels[0][0]), float(values[0][0]),
                       alternatives, elapsed, bundle["version"], bundle["threshold"], owner=owner)


@app.get("/api/health")
def health(request: Request):
    bundle = request.app.state.bundle
    return {"status": "ok" if bundle else "degraded", "model_ready": bundle is not None,
            "model_version": bundle["version"] if bundle else None, "class_count": len(CLASSES),
            "max_upload_bytes": MAX_BYTES}


@app.get("/api/ready")
def ready(request: Request):
    if request.app.state.bundle is None or not (DIST / "index.html").is_file():
        raise HTTPException(503, "Приложение ещё не готово к работе.")
    return {"status": "ready"}


@app.post("/api/predict", status_code=201)
async def predict(request: Request, file: Annotated[UploadFile, File()]):
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(503, "Обученная модель недоступна. Проверьте файл модели и перезапустите сервер.")
    raw = await file.read(MAX_BYTES + 1)
    return await run_in_threadpool(classify, bundle, request.app.state.history, file.filename, raw, owner=history_owner(request))


@app.get("/api/classes")
def classes():
    return [{"id": key, "name": LABELS[key], "color": COLORS[key]} for key in CLASSES]


@app.get("/api/dataset")
def dataset():
    return {**artifact("dataset_summary.json"), "gallery": artifact("dataset_gallery.json")}


@app.get("/api/metrics")
def metrics():
    return artifact("metrics.json")


@app.get("/api/experiments")
def experiments():
    return artifact("experiments.json")


@app.get("/api/errors")
def errors():
    return {"errors": artifact("errors.json"), "robustness": artifact("robustness.json")}


class Review(BaseModel):
    status: Literal["confirmed", "corrected", "pending"]
    class_id: str | None = None


def filters(category, status):
    if category and category not in CLASSES:
        raise HTTPException(422, "Неизвестная категория.")
    if status and status not in STATUSES:
        raise HTTPException(422, "Неизвестный статус.")


@app.get("/api/history")
def history(request: Request, q: Annotated[str, Query(max_length=160)] = "", category: str = "", status: str = "",
            limit: Annotated[int, Query(ge=1, le=100)] = 24, offset: Annotated[int, Query(ge=0)] = 0):
    filters(category, status)
    return request.app.state.history.listing(q.strip(), category, status, limit, offset, owner=history_owner(request))


@app.get("/api/history/export")
def export(request: Request, q: Annotated[str, Query(max_length=160)] = "", category: str = "", status: str = ""):
    filters(category, status)
    return StreamingResponse(request.app.state.history.export(q.strip(), category, status, owner=history_owner(request)),
                             media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="ecosort-history.csv"',
                                                             "Cache-Control": "no-store"})


@app.get("/api/history/{id}")
def history_record(request: Request, id: UUID):
    item = request.app.state.history.get(str(id), owner=history_owner(request))
    if item is None:
        raise HTTPException(404, "Запись не найдена.")
    return item


@app.get("/api/history/{id}/image")
def history_image(request: Request, id: UUID):
    image = request.app.state.history.get_image(str(id), owner=history_owner(request))
    if image is None:
        raise HTTPException(404, "Фотография не найдена.")
    return Response(image, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


@app.patch("/api/history/{id}")
def review(request: Request, id: UUID, update: Review):
    if update.status == "corrected":
        if update.class_id not in CLASSES:
            raise HTTPException(422, "Выберите новую категорию.")
    elif update.class_id is not None:
        raise HTTPException(422, "Укажите категорию только для исправления.")
    item = request.app.state.history.review(str(id), update.status, update.class_id, owner=history_owner(request))
    if item is None:
        raise HTTPException(404, "Запись не найдена.")
    return item


@app.delete("/api/history/{id}", status_code=204)
def delete(request: Request, id: UUID):
    if not request.app.state.history.delete(str(id), owner=history_owner(request)):
        raise HTTPException(404, "Запись не найдена.")
    return Response(status_code=204)


if (RESULTS / "media").is_dir():
    app.mount("/media", StaticFiles(directory=RESULTS / "media"), name="research_photographs")
if (DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="frontend_assets")


@app.get("/{path:path}", include_in_schema=False)
def frontend(path: str):
    if path in {"api", "media", "assets"} or path.startswith(("api/", "media/", "assets/")):
        raise HTTPException(404, "Страница или ресурс не найдены.")
    if path == "favicon.svg" and (DIST / path).is_file():
        return FileResponse(DIST / path)
    index = DIST / "index.html"
    if not index.is_file():
        raise HTTPException(503, "Интерфейс не собран. Выполните npm run build в папке frontend.")
    return FileResponse(index, headers={"Cache-Control": "no-cache"})
