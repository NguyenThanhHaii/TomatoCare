import json

from fastapi import APIRouter, Request
from pydantic import BaseModel

from .artifacts import HERE
from backend.m2 import IDENTITY
from backend.schema import ApiResponse, envelope


class Experiment(BaseModel):
    dataset: str
    version: str
    source: str
    results: dict | list


def routes(app):
    content = json.loads((HERE / "lab.json").read_text("utf8"))
    router = APIRouter(prefix="/api/v1/experiments", tags=["AI Lab"])

    def endpoint(key, source):
        def report(request: Request):
            return envelope(
                request,
                dict(
                    dataset="D1 · PlantVillage / Validation",
                    version=IDENTITY["version"],
                    source=source,
                    results=content[key],
                ),
            )

        router.add_api_route(
            "/" + key,
            report,
            name=key,
            operation_id="lab_" + key,
            response_model=ApiResponse[Experiment],
        )

    for key, source in dict(
        dataset="Phân tập và kiểm định",
        models="Đối chiếu · 15 cấu hình",
        training="Nhật ký huấn luyện theo epoch",
        ablation="Kết quả và dự đoán từng nhánh",
        errors="Ma trận kiểm định",
        comparison="Dự đoán lưu sẵn · mã ảnh ẩn danh",
    ).items():
        endpoint(key, source)
    app.include_router(router)
