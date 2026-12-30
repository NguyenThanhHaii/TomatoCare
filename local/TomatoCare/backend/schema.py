from datetime import datetime, timezone
from typing import Annotated, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")
Score = Annotated[float, Field(ge=0, le=1)]
Text = Annotated[str, Field(min_length=1)]
Label = Literal["Healthy", "Early Blight", "Late Blight", "Leaf Mold"]


def now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class Meta(BaseModel):
    request_id: Text
    timestamp: str = Field(
        default_factory=now, pattern="Z$", json_schema_extra={"format": "date-time"}
    )
    api_version: Literal["v1"] = "v1"
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)


class Pagination(BaseModel):
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)
    total_items: int = Field(ge=0)
    total_pages: int = Field(ge=0)
    has_next: bool
    has_previous: bool


class PageMeta(Meta):
    pagination: Pagination


class ApiResponse(BaseModel, Generic[T]):
    message: Text
    data: T
    meta: Meta


class Page(ApiResponse[list[T]], Generic[T]):
    meta: PageMeta


class Problem(BaseModel):
    type: str = Field(json_schema_extra={"format": "uri-reference"})
    title: Text
    status: int = Field(ge=400, le=599)
    detail: Text
    code: Text
    request_id: Text
    timestamp: str = Field(pattern="Z$", json_schema_extra={"format": "date-time"})


class Health(BaseModel):
    status: Literal["ready"]


class ModelIdentity(BaseModel):
    name: Text
    version: Text


class Model(BaseModel):
    model: ModelIdentity
    classes: list[Label] = Field(
        json_schema_extra={
            "const": ["Healthy", "Early Blight", "Late Blight", "Leaf Mold"]
        }
    )
    temperature: float = Field(gt=0)
    threshold: Score | None


class Probabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")
    Healthy: Score
    early: Score = Field(alias="Early Blight")
    late: Score = Field(alias="Late Blight")
    mold: Score = Field(alias="Leaf Mold")


class Prediction(BaseModel):
    model: ModelIdentity
    prediction_status: Literal["OK", "UNCERTAIN"]
    predicted_class: Label
    confidence: Score
    probabilities: Probabilities
    threshold: Score | None
    inference_ms: float = Field(ge=0)


def envelope(request, data, pagination=None):
    meta = {"request_id": request.state.rid}
    if pagination is not None:
        meta["pagination"] = pagination
    return dict(message="Success", data=data, meta=meta)
