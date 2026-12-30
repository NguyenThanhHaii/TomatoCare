"""TomatoCare modular monolith. Start with one uvicorn worker."""

import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile

from . import garden
from .m2 import IDENTITY, M2, decode_image, read_photo
from .m2 import MAX_BYTES as MAX_BYTES
from .schema import ApiResponse, Health, Model, Prediction, envelope
from .web import Reviews, configure, finish


def create_app(predictor_factory=M2):
    @asynccontextmanager
    async def lifespan(app):
        garden.setup(app)
        app.state.predictor = None
        try:
            app.state.predictor = predictor_factory()
        except Exception:
            logging.warning("M2 unavailable. Check mounted artifacts and hashes.")
        with ThreadPoolExecutor(max_workers=1) as pool:
            app.state.pool = pool
            yield
        app.state.predictor = None
        app.state.engine.dispose()

    app = FastAPI(
        title="TomatoCare",
        version="1.0.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    configure(app)
    admission = Lock()
    reviews = Reviews()

    def ready():
        if app.state.predictor is None:
            raise HTTPException(503)
        return app.state.predictor

    @app.get(
        "/api/v1/health",
        response_model=ApiResponse[Health],
        operation_id="checkHealth",
        tags=["System"],
    )
    def health(request: Request):
        ready()
        return envelope(request, {"status": "ready"})

    @app.get(
        "/api/v1/model/info",
        response_model=ApiResponse[Model],
        operation_id="getModelInfo",
        tags=["Model"],
    )
    def info(request: Request):
        return envelope(request, ready().info)

    def run(predictor, raw):
        with decode_image(raw) as image:
            return predictor.predict(image)

    async def infer(file):
        raw = read_photo(file)
        predictor = ready()
        if not admission.acquire(False):
            raise HTTPException(429)
        try:
            task = app.state.pool.submit(run, predictor, raw)
        except Exception:
            admission.release()
            raise HTTPException(503) from None
        # HTTP có thể hết hạn trước tác vụ CPU, chỉ nhả khóa khi tác vụ kết thúc.
        task.add_done_callback(lambda _: admission.release())
        try:
            result = await asyncio.wait_for(
                asyncio.wrap_future(task), float(os.getenv("INFERENCE_TIMEOUT", "25"))
            )
            return raw, result
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(503) from None

    @app.post(
        "/api/v1/predict",
        response_model=ApiResponse[Prediction],
        operation_id="predictLeaf",
        tags=["Inference"],
    )
    async def predict(request: Request, response: Response, file: UploadFile):
        """JPEG hoặc PNG ≤ 10 MiB. Không lưu ảnh. Điểm ≥ ngưỡng mới trả OK. Ảnh ngoài phạm vi vẫn có thể đạt điểm cao."""
        raw, result = await infer(file)
        response.headers["X-Review-Token"] = reviews.issue(
            request.state.sid, raw, result
        )
        return envelope(request, result)

    @app.get("/health", include_in_schema=False)
    def legacy_health():
        engine = getattr(ready(), "engine", None)
        return dict(
            status="ready",
            model_identifier=getattr(engine, "identifier", IDENTITY["version"]),
            runtime="onnx",
            profile=getattr(engine, "profile", "M2"),
            metadata_source=getattr(engine, "metadata_source", "policy"),
        )

    @app.post("/predict", include_in_schema=False)
    async def legacy_predict(file: UploadFile):
        _, result = await infer(file)
        return {
            **{
                k: result[k]
                for k in (
                    "predicted_class",
                    "confidence",
                    "probabilities",
                    "inference_ms",
                )
            },
            "model_identifier": result.get("model_identifier", IDENTITY["version"]),
        }

    garden.routes(app, reviews)
    from fastapi.responses import RedirectResponse

    @app.get("/lab", include_in_schema=False)
    @app.get("/ai-lab", include_in_schema=False)
    @app.get("/lab/{rest:path}", include_in_schema=False)
    @app.get("/ai-lab/{rest:path}", include_in_schema=False)
    def old_page(rest: str = ""):
        return RedirectResponse("/", status_code=302)

    finish(app)
    return app


app = create_app()
