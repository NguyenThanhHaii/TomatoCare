import time

BOOT = time.perf_counter()
import asyncio, threading, uuid
from typing import Literal
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, Request, UploadFile, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteError
from backend.schema import (ApiResponse, Label, ModelIdentity, Probabilities, Problem, Score, envelope, now)
from backend.m2 import read_photo, MAX_BYTES
from .engine import Engine, ms
from .artifacts import HERE
from . import lab

engine = Engine()
lock = threading.Lock()
pool = ThreadPoolExecutor(1)


def initialize():
    try:
        engine.load()
        engine.status["startup_ms"] = ms(BOOT)
    except Exception:
        engine.status.update(state="failed")


@asynccontextmanager
async def life(app):
    pool.submit(initialize)
    yield
    pool.shutdown(wait=True)


app = FastAPI(title="TomatoCare Lab", docs_url=None, redoc_url=None, lifespan=life)


def fail(r, status):
    text = {
        400: "Yêu cầu không hợp lệ",
        403: "Chỉ dùng tại máy này",
        404: "Không tìm thấy",
        413: "Ảnh vượt 10 MiB",
        415: "Chỉ dùng JPG hoặc PNG",
        422: "Không đọc được ảnh hoặc ảnh quá 20 MP",
        429: "Máy đang bận, hãy thử lại",
        503: "Mô hình chưa sẵn sàng",
    }.get(status, "Không thể xử lý yêu cầu")
    return JSONResponse(
        dict(
            type="about:blank",
            title=text,
            detail=text,
            status=status,
            request_id=r.state.rid,
            timestamp=now(),
            code=f"LAB_{status}",
        ),
        status_code=status,
        media_type="application/problem+json",
    )


@app.middleware("http")
async def local(r: Request, call_next):
    r.state.rid = uuid.uuid4().hex
    r.scope["headers"] = [(k, v) for k, v in r.scope["headers"] if k != b"cookie"]
    try:
        if r.url.hostname not in ("127.0.0.1", "localhost") or (
            r.headers.get("origin")
            and r.headers["origin"] != str(r.base_url).rstrip("/")
        ):
            raise HTTPException(403)
        if r.method == "POST":
            limit = MAX_BYTES + 65536
            if int(r.headers.get("content-length", 0)) > limit:
                raise HTTPException(413)
            buf = bytearray()
            async for chunk in r.stream():
                if len(buf) + len(chunk) > limit:
                    raise HTTPException(413)
                buf.extend(chunk)
            r._body = bytes(buf)
        res = await call_next(r)
    except HTTPException as exc:
        res = fail(r, exc.status_code)
    except Exception:
        res = fail(r, 500)
    res.headers.update(
        {
            "Cache-Control": "no-store",
            "X-Request-ID": r.state.rid,
            "Cross-Origin-Resource-Policy": "same-origin",
            "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        }
    )
    return res


@app.exception_handler(RequestValidationError)
async def invalid(r, exc):
    return fail(r, 422)


@app.exception_handler(StarletteError)
async def error(r, exc):
    return fail(r, exc.status_code)


class Availability(BaseModel):
    state: Literal["warming", "ready", "partial", "failed"]
    available: list[str]
    failures: dict[str, str]
    cold_ms: float | None = None
    startup_ms: float | None = None
    torch: str | None = None
    torchvision: str | None = None
    training_torchvision: str | None = None


class Row(BaseModel):
    id: str
    architecture: str


class Unavailable(Row):
    error: Literal["MODEL_UNAVAILABLE", "FORWARD_FAILED"]


class Result(Row):
    predicted_class: Label
    confidence: Score
    probabilities: Probabilities
    inference_ms: float = Field(ge=0)
    model: ModelIdentity | None = None
    prediction_status: Literal["OK", "UNCERTAIN"] | None = None
    threshold: Score | None = None


class Comparison(BaseModel):
    rows: list[Unavailable | Result] = Field(min_length=11, max_length=11)
    votes: dict[Label, int]
    success: int = Field(ge=0, le=11)
    wall_ms: float = Field(ge=0)


@app.get("/health", response_model=ApiResponse[Availability], response_model_exclude_none=True)
def health(request: Request):
    return envelope(request, engine.status)


@app.post("/compare", response_model=ApiResponse[Comparison], response_model_exclude_none=True)
async def compare(request: Request, file: UploadFile):
    """Chạy M2 rồi B01–B10 trên một ảnh mới. Không lưu kết quả."""
    if engine.status["state"] not in ("partial", "ready"):
        raise HTTPException(503)
    if not lock.acquire(False):
        raise HTTPException(429)
    try:
        task = pool.submit(engine.compare, read_photo(file))
    except Exception:
        lock.release()
        raise
    task.add_done_callback(lambda _: lock.release())
    return envelope(request, await asyncio.wrap_future(task))


@app.get("/docs", include_in_schema=False)
def docs():
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title="TomatoCare Lab",
        swagger_js_url="/swagger/swagger-ui-bundle.js",
        swagger_css_url="/swagger/swagger-ui.css",
        swagger_favicon_url="/icon.svg",
        swagger_ui_parameters={"validatorUrl": None},
    )


lab.routes(app)


def document_api():
    # Preserve the original six operations including Problem Details and request IDs.
    spec = app.openapi()
    spec["components"]["schemas"]["Problem"] = Problem.model_json_schema()
    for path, methods in spec["paths"].items():
        for operation in methods.values():
            operation["security"] = []
            responses = operation["responses"]
            errors = {500: "Lỗi nội bộ"}
            if path == "/compare":
                errors.update({
                    400: "Yêu cầu không hợp lệ", 403: "Chỉ dùng tại máy này",
                    413: "Ảnh vượt giới hạn", 415: "Chỉ dùng JPG hoặc PNG",
                    422: "Không đọc được ảnh", 429: "Máy đang bận", 503: "Chưa sẵn sàng"
                })
            for status, message in errors.items():
                responses[str(status)] = {
                    "description": message,
                    "content": {"application/problem+json": {"schema": {"$ref": "#/components/schemas/Problem"}}},
                }
            for response in responses.values():
                response["headers"] = {"X-Request-ID": {"required": True, "schema": {"type": "string", "minLength": 1}}}


document_api()
app.mount("/", StaticFiles(directory=HERE / "dist", html=True, check_dir=False))
