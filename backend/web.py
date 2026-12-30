import hashlib
import os
import secrets
from collections import OrderedDict
from threading import Lock
from time import monotonic
from uuid import uuid4

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from starlette.exceptions import HTTPException as StarletteError
from starlette.responses import JSONResponse
from starlette.staticfiles import StaticFiles

from .m2 import HERE, IDENTITY, MAX_BYTES
from .schema import Problem, now

ERRORS = {
    400: ("BAD_REQUEST", "Yêu cầu không đọc được"),
    403: ("FORBIDDEN", "Yêu cầu không được phép"),
    404: ("NOT_FOUND", "Không tìm thấy dữ liệu"),
    405: ("METHOD_NOT_ALLOWED", "Phương thức không hỗ trợ"),
    409: ("REVIEW_EXPIRED", "Ảnh hoặc phiên đã thay đổi. Vui lòng phân tích lại."),
    413: ("FILE_TOO_LARGE", "Ảnh vượt 10 MiB"),
    415: ("UNSUPPORTED_MEDIA_TYPE", "Chỉ nhận JPEG hoặc PNG"),
    422: ("INVALID_IMAGE", "Thiếu ảnh, ảnh rỗng hoặc không giải mã được"),
    429: ("SERVICE_BUSY", "Dịch vụ đang bận"),
    500: ("INTERNAL_ERROR", "Lỗi nội bộ"),
    503: ("MODEL_UNAVAILABLE", "Mô hình chưa sẵn sàng"),
}


class Reviews:
    """Short-lived review tickets, scoped to one worker. Never cache image bytes."""

    def __init__(self):
        self.lock = Lock()
        self.items = OrderedDict()

    def issue(self, sid, raw, result):
        # Ràng buộc kết quả với phiên và băm ảnh, không giữ ảnh khi chờ xác nhận.
        key = secrets.token_urlsafe(32)
        with self.lock:
            self.items[key] = (
                monotonic() + 1800,
                sid,
                hashlib.sha256(raw).digest(),
                result,
            )
            while (
                len(self.items) > 1024
                or self.items[next(iter(self.items))][0] < monotonic()
            ):
                self.items.popitem(last=False)
        return key

    def resolve(self, key, sid, raw):
        with self.lock:
            item = self.items.get(key)
        if (
            not item
            or item[0] < monotonic()
            or sid != item[1]
            or hashlib.sha256(raw).digest() != item[2]
            or item[3]["model"] != IDENTITY
        ):
            raise HTTPException(409)
        return item[3]


def problem(req, status, override=None):
    code, title = override or ERRORS.get(status, ERRORS[500])
    body = Problem(
        type="urn:tomatocare:problem:" + code.lower().replace("_", "-"),
        title=title,
        status=status,
        detail=title,
        code=code,
        request_id=req.state.rid,
        timestamp=now(),
    )
    legacy = req.url.path in ("/health", "/predict")
    data = {"detail": title} if legacy else body.model_dump()
    if req.url.path == "/health":
        data["status"] = "unavailable"
    return JSONResponse(
        data,
        status_code=status,
        media_type="application/json" if legacy else "application/problem+json",
        headers={"Retry-After": "2"} if status == 429 else {},
    )


def configure(app):
    origins = [s.strip() for s in os.getenv("CORS_ORIGINS", "").split(",") if s.strip()]
    if "*" in origins:
        raise ValueError("Explicit origins required")

    @app.exception_handler(StarletteError)
    async def error(req, e):
        return problem(
            req, e.status_code, e.detail if isinstance(e.detail, tuple) else None
        )

    @app.exception_handler(RequestValidationError)
    async def validation(req, e):
        return problem(
            req,
            422,
            None
            if req.url.path.endswith("/predict")
            else ("INVALID_INPUT", "Kiểm tra lại thông tin đã nhập."),
        )

    @app.middleware("http")
    async def private(req: Request, call_next):
        req.state.rid = uuid4().hex
        token = req.cookies.get("tc_session")
        fresh = not token or len(token) != 43
        if fresh:
            token = secrets.token_urlsafe(32)
        req.state.sid = hashlib.sha256(token.encode()).hexdigest()
        try:
            if req.method in ("POST", "PATCH", "DELETE"):
                origin = req.headers.get("origin")
                if (
                    origin
                    and origin != str(req.base_url).rstrip("/")
                    and origin not in origins
                ):
                    raise HTTPException(403)
                limit = MAX_BYTES + 65536
                try:
                    length = int(req.headers.get("content-length", "0"))
                    if length < 0:
                        raise ValueError
                except ValueError:
                    raise HTTPException(400) from None
                if length > limit:
                    raise HTTPException(413)
                body = bytearray()
                async for part in req.stream():
                    if len(body) + len(part) > limit:
                        raise HTTPException(413)
                    body.extend(part)
                req._body = bytes(body)
            res = await call_next(req)
        except HTTPException as e:
            res = problem(req, e.status_code)
        except Exception:
            res = problem(req, 500)
        if fresh and req.url.path.startswith("/api/v1/"):
            res.set_cookie(
                "tc_session",
                token,
                max_age=31536000,
                httponly=True,
                secure=os.getenv("COOKIE_SECURE") == "1",
                samesite="strict",
            )
        res.headers.update(
            {
                "X-Request-ID": req.state.rid,
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
            }
        )
        return res

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Request-ID", "X-Review-Token", "Location"],
    )

    @app.get("/docs", include_in_schema=False)
    def docs():
        return get_swagger_ui_html(
            openapi_url="/openapi.json",
            title="TomatoCare API",
            swagger_js_url="/swagger/swagger-ui-bundle.js",
            swagger_css_url="/swagger/swagger-ui.css",
            swagger_favicon_url="/icon.svg",
            swagger_ui_parameters={
                "validatorUrl": None,
                "defaultModelsExpandDepth": -1,
            },
        )


def finish(app):
    generate = app.openapi

    def schema():
        doc = generate()
        components = doc["components"]
        components["schemas"]["Problem"] = Problem.model_json_schema()
        components["securitySchemes"] = {
            "Session": {
                "type": "apiKey",
                "in": "cookie",
                "name": "tc_session",
                "description": "Phiên ẩn danh do máy chủ cấp tự động.",
            }
        }
        for path, methods in doc["paths"].items():
            for method, operation in methods.items():
                resp = operation["responses"]
                private = any(k in path for k in ("/plants", "/predictions"))
                operation["security"] = [{"Session": []}] if private else []
                codes = {500}
                if method != "get":
                    codes.update([400, 403, 413])
                if "422" in resp:
                    codes.add(422)
                if "{" in path:
                    codes.add(404)
                if path.endswith(("/health", "/model/info", "/predict")):
                    codes.add(503)
                if path.endswith("/predict"):
                    codes.update([415, 429])
                if path.endswith("/predictions") and method == "post":
                    codes.update([404, 409, 415])
                for c in codes:
                    desc = ERRORS[c][1]
                    if c == 422 and not path.endswith("/predict"):
                        desc = "Dữ liệu không hợp lệ"
                    resp[str(c)] = {
                        "description": desc,
                        "content": {
                            "application/problem+json": {
                                "schema": {"$ref": "#/components/schemas/Problem"}
                            }
                        },
                    }
                for status, item in resp.items():
                    h = item["headers"] = {
                        "X-Request-ID": {
                            "required": True,
                            "schema": {"type": "string", "minLength": 1},
                        }
                    }
                    if status == "429":
                        h["Retry-After"] = {"schema": {"type": "integer", "minimum": 1}}
                    if status == "201":
                        h["Location"] = {"schema": {"type": "string"}}
                    if status == "200" and path.endswith("/predict"):
                        h["X-Review-Token"] = {
                            "schema": {"type": "string"},
                            "description": "Đối chiếu trong 30 phút với cùng ảnh và phiên.",
                        }
                        upload = operation["requestBody"]["content"][
                            "multipart/form-data"
                        ]
                        upload["encoding"] = {
                            "file": {"contentType": "image/jpeg, image/png"}
                        }
        return doc

    app.openapi = schema
    dist = HERE.parent / "frontend/dist"
    if dist.is_dir():

        @app.api_route(
            "/api/{rest:path}",
            methods=["GET", "POST", "DELETE", "PATCH", "PUT"],
            include_in_schema=False,
        )
        def missing(rest: str):
            raise HTTPException(404)

        app.mount("/", StaticFiles(directory=dist, html=True))
