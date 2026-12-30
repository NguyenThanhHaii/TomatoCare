"""Private garden repository. DB keys never contain user filenames or cookies."""

import base64
import hashlib
import io
import os
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import httpx
from fastapi import (
    APIRouter,
    Depends,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.engine import make_url
from sqlalchemy import (
    Float,
    ForeignKey,
    String,
    create_engine,
    event,
    func,
    select,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from .m2 import CONTRACT, HERE, IDENTITY, LABELS, decode_image, read_photo, storage_headers
from .schema import ApiResponse, Label, Page, Prediction, envelope, now


def uid():
    return uuid4().hex


class Base(DeclarativeBase):
    pass


class Owner(Base):
    __tablename__ = "anonymous_sessions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[str] = mapped_column(default=now)


class Plant(Base):
    __tablename__ = "plants"
    id: Mapped[str] = mapped_column(primary_key=True, default=uid)
    owner: Mapped[str] = mapped_column(ForeignKey("anonymous_sessions.id"), index=True)
    name: Mapped[str]
    note: Mapped[str]
    created_at: Mapped[str] = mapped_column(default=now)


class Disease(Base):
    __tablename__ = "disease_classes"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    label: Mapped[str] = mapped_column(unique=True)
    title: Mapped[str]
    signs: Mapped[str]
    care: Mapped[str]


class Version(Base):
    __tablename__ = "model_versions"
    id: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str]
    temperature: Mapped[float]
    threshold: Mapped[float | None]


class Record(Base):
    __tablename__ = "predictions"
    id: Mapped[str] = mapped_column(primary_key=True, default=uid)
    owner: Mapped[str] = mapped_column(ForeignKey("anonymous_sessions.id"), index=True)
    plant_id: Mapped[str | None] = mapped_column(
        ForeignKey("plants.id", ondelete="SET NULL"), index=True
    )
    version: Mapped[str | None] = mapped_column(ForeignKey("model_versions.id"))
    top: Mapped[int | None] = mapped_column(ForeignKey("disease_classes.id"))
    status: Mapped[str]
    inference_ms: Mapped[float | None]
    ticket: Mapped[str | None] = mapped_column(unique=True)
    created_at: Mapped[str] = mapped_column(default=now, index=True)


class Score(Base):
    __tablename__ = "prediction_scores"
    prediction_id: Mapped[str] = mapped_column(
        ForeignKey("predictions.id", ondelete="CASCADE"), primary_key=True
    )
    class_id: Mapped[int] = mapped_column(
        ForeignKey("disease_classes.id"), primary_key=True
    )
    value: Mapped[float] = mapped_column(Float)


class Feedback(Base):
    __tablename__ = "feedback"
    id: Mapped[str] = mapped_column(primary_key=True, default=uid)
    prediction_id: Mapped[str] = mapped_column(
        ForeignKey("predictions.id", ondelete="CASCADE"), index=True
    )
    action: Mapped[str]
    class_id: Mapped[int | None] = mapped_column(ForeignKey("disease_classes.id"))
    note: Mapped[str]
    created_at: Mapped[str] = mapped_column(default=now)


class Data(BaseModel):
    model_config = ConfigDict(
        from_attributes=True, extra="forbid", str_strip_whitespace=True
    )


class PlantData(Data):
    name: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=500)


class PlantView(PlantData):
    id: str
    created_at: str


class PlantEdit(Data):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    note: str | None = Field(default=None, max_length=500)


class DiseaseView(Data):
    id: int
    label: Label
    title: str
    signs: str
    care: str


Action = Literal["confirm", "correct", "unknown", "manual"]


class Comment(Data):
    action: Action
    label: Label | None = None
    note: str = Field(default="", max_length=500)


class CommentView(Comment):
    id: str
    created_at: str


class Summary(Data):
    id: str
    plant_id: str | None
    created_at: str
    ai: Prediction | None
    review: CommentView


class Detail(Summary):
    photo: str


class Storage:
    def __init__(self, root):
        self.folder = root / "photos"
        self.remote = os.getenv("SUPABASE_URL")
        if self.remote:
            if os.getenv("PRIVATE_BUCKET") != "tc-private" or os.getenv("ARTIFACT_BUCKET") != "tc-m2":
                raise ValueError("Expected separate private buckets")
            if not self.remote.startswith("https://"):
                raise ValueError("HTTPS required")
            self.endpoint = (
                self.remote.rstrip("/")
                + "/storage/v1/object/"
                + os.environ["PRIVATE_BUCKET"]
                + "/"
            )
            self.headers = {
                **storage_headers(),
                "Content-Type": "image/jpeg",
            }
        else:
            self.folder.mkdir(exist_ok=True, parents=True)

    def access(self, op, id, data=None):
        name = id + ".jpg"
        if self.remote:
            r = httpx.request(
                op, self.endpoint + name, headers=self.headers, content=data, timeout=15
            )
            if op == "DELETE" and r.status_code == 404:
                return
            r.raise_for_status()
            return r.content
        path = self.folder / name
        if op == "GET":
            return path.read_bytes()
        if op == "POST":
            return path.write_bytes(data)
        path.unlink(missing_ok=True)


def set_schema(connection, _):
    previous = connection.autocommit
    connection.autocommit = True
    try:
        with connection.cursor() as cursor:
            cursor.execute("SET search_path TO tomatocare")
            cursor.execute("SELECT current_schema()")
            if cursor.fetchone()[0] != "tomatocare":
                raise RuntimeError("Missing tomatocare schema or USAGE grant")
    finally:
        connection.autocommit = previous


def setup(app):
    if os.getenv("RENDER") or os.getenv("ARTIFACT_BUCKET") or os.getenv("SUPABASE_URL"):
        if not all(os.getenv(k) for k in ("SUPABASE_URL", "DATABASE_URL", "ARTIFACT_BUCKET", "PRIVATE_BUCKET", "SUPABASE_SERVICE_KEY")):
            raise ValueError("Incomplete cloud settings")
    root = Path(os.getenv("DATA_DIR", HERE.parent / "data/garden"))
    app.state.storage = Storage(root)
    url = os.getenv("DATABASE_URL") or "sqlite:///" + (root / "garden.db").as_posix()
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    target = make_url(url)
    if os.getenv("SUPABASE_URL") and target.drivername != "postgresql+psycopg":
        raise ValueError("Cloud database requires psycopg")
    if target.drivername == "postgresql+psycopg":
        if target.query.get("sslmode") not in ("require", "verify-ca", "verify-full"):
            target = target.update_query_dict({"sslmode": "require"})
        engine = create_engine(target, pool_pre_ping=True, pool_size=3, max_overflow=1, hide_parameters=True)
        event.listen(engine, "connect", set_schema, insert=True)
    else:
        engine = create_engine(target, pool_pre_ping=True)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def fk(c, _):
            c.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    with Session(engine) as db:
        import json

        for i, item in enumerate(
            json.loads((HERE / "diseases.json").read_text("utf8"))
        ):
            db.merge(Disease(id=i, label=LABELS[i], **item))
        db.merge(
            Version(
                id=IDENTITY["version"],
                name=IDENTITY["name"],
                temperature=CONTRACT["T"],
                threshold=CONTRACT["tau"],
            )
        )
        db.commit()
    app.state.engine = engine


class Repo:
    def __init__(self, request, db):
        self.sid = request.state.sid
        self.request = request
        self.db = db
        self.files = request.app.state.storage

    def owner(self):
        if not self.db.get(Owner, self.sid):
            self.db.add(Owner(id=self.sid))
            try:
                self.db.commit()
            except IntegrityError:
                self.db.rollback()

    def get(self, model, id):
        # Bản ghi riêng chỉ thuộc phiên tạo ra nó, kể cả khi truy vấn trực tiếp bằng ID.
        obj = self.db.get(model, id)
        if not obj or getattr(obj, "owner", self.sid) != self.sid:
            raise HTTPException(404)
        return obj

    def page(self, q, page, size, build=lambda row: row):
        n = self.db.scalar(select(func.count()).select_from(q.subquery()))
        pages = (n + size - 1) // size
        rows = self.db.scalars(q.offset((page - 1) * size).limit(size))
        return envelope(
            self.request,
            [build(row) for row in rows],
            dict(
                page=page,
                page_size=size,
                total_items=n,
                total_pages=pages,
                has_next=page < pages,
                has_previous=page > 1,
            ),
        )

    def comments(self, id):
        return (
            select(Feedback)
            .where(Feedback.prediction_id == id)
            .order_by(Feedback.created_at.desc(), Feedback.id.desc())
        )

    def view(self, row, photo=False):
        ai = None
        if row.version:
            version = self.db.get(Version, row.version)
            scores = {
                LABELS[s.class_id]: s.value
                for s in self.db.scalars(
                    select(Score).where(Score.prediction_id == row.id)
                )
            }
            ai = dict(
                predicted_class=LABELS[row.top],
                confidence=scores[LABELS[row.top]],
                probabilities=scores,
                prediction_status=row.status,
                threshold=version.threshold,
                inference_ms=row.inference_ms,
                model=dict(name=version.name, version=version.id),
            )
        item = dict(
            id=row.id,
            plant_id=row.plant_id,
            created_at=row.created_at,
            ai=ai,
            review=comment_view(self.db.scalar(self.comments(row.id))),
        )
        if photo:
            item["photo"] = (
                "data:image/jpeg;base64,"
                + base64.b64encode(self.files.access("GET", row.id)).decode()
            )
        return item


def repository(request: Request):
    with Session(request.app.state.engine, expire_on_commit=False) as db:
        yield Repo(request, db)


def comment_view(c):
    return dict(
        id=c.id,
        action=c.action,
        label=LABELS[c.class_id] if c.class_id is not None else None,
        note=c.note,
        created_at=c.created_at,
    )


def add_comment(repo, row, action, label, note):
    cid = LABELS.index(label) if label else None
    if action == "confirm":
        if row.top is None or (cid is not None and cid != row.top):
            raise HTTPException(422, ("INVALID_REVIEW", "Không thể xác nhận nhãn này."))
        cid = row.top
    elif (
        (action == "manual" and row.top is not None)
        or (action == "correct" and (row.top is None or cid in (None, row.top)))
        or (action == "unknown" and cid is not None)
    ):
        raise HTTPException(422, ("INVALID_REVIEW", "Hãy kiểm tra lựa chọn."))
    c = Feedback(prediction_id=row.id, action=action, class_id=cid, note=note.strip())
    repo.db.add(c)
    return c


DB = Annotated[Repo, Depends(repository)]
Number = Annotated[int, Query(ge=1, le=1000000)]
Size = Annotated[int, Query(ge=1, le=100)]


def routes(app, reviews):
    api = APIRouter(prefix="/api/v1", tags=["Vườn và thư viện"])

    @api.get("/diseases", response_model=ApiResponse[list[DiseaseView]])
    def diseases(r: DB):
        return envelope(
            r.request, r.db.scalars(select(Disease).order_by(Disease.id)).all()
        )

    @api.get("/diseases/{id}", response_model=ApiResponse[DiseaseView])
    def disease(id: int, r: DB):
        return envelope(r.request, r.get(Disease, id))

    @api.get("/plants", response_model=Page[PlantView])
    def plants(r: DB, page: Number = 1, page_size: Size = 20):
        return r.page(
            select(Plant).where(Plant.owner == r.sid).order_by(Plant.created_at.desc()),
            page,
            page_size,
        )

    @api.post("/plants", response_model=ApiResponse[PlantView], status_code=201)
    def create_plant(data: PlantData, r: DB, response: Response):
        r.owner()
        p = Plant(owner=r.sid, **data.model_dump())
        r.db.add(p)
        r.db.commit()
        response.headers["Location"] = "/api/v1/plants/" + p.id
        return envelope(r.request, p)

    @api.get("/plants/{id}", response_model=ApiResponse[PlantView])
    def plant(id: str, r: DB):
        return envelope(r.request, r.get(Plant, id))

    @api.patch("/plants/{id}", response_model=ApiResponse[PlantView])
    def update_plant(id: str, data: PlantEdit, r: DB):
        p = r.get(Plant, id)
        fields = data.model_dump(exclude_none=True)
        if not fields:
            raise HTTPException(422, ("INVALID_INPUT", "Cần tên hoặc ghi chú."))
        for key, value in fields.items():
            setattr(p, key, value)
        r.db.commit()
        return envelope(r.request, p)

    @api.delete("/plants/{id}", status_code=204)
    def delete_plant(id: str, r: DB):
        r.db.delete(r.get(Plant, id))
        r.db.commit()
        return Response(status_code=204)

    @api.get("/predictions", response_model=Page[Summary])
    def history(
        r: DB, plant_id: str | None = None, page: Number = 1, page_size: Size = 20
    ):
        q = select(Record).where(Record.owner == r.sid)
        if plant_id is not None:
            q = q.where(Record.plant_id == r.get(Plant, plant_id).id)
        return r.page(q.order_by(Record.created_at.desc()), page, page_size, r.view)

    @api.post("/predictions", response_model=ApiResponse[Summary], status_code=201)
    def save(
        r: DB,
        response: Response,
        file: UploadFile,
        confirmed: Annotated[bool, Form()],
        action: Annotated[Action, Form()],
        label: Annotated[Label | None, Form()] = None,
        ticket: Annotated[str | None, Form(max_length=128)] = None,
        plant_id: Annotated[str | None, Form()] = None,
        note: Annotated[str, Form(max_length=500)] = "",
    ):
        """Gửi lại cùng ảnh và ticket từ X-Review-Token sau khi kiểm tra. manual không dùng ticket hoặc điểm AI."""
        if not confirmed or (action == "manual") == bool(ticket):
            raise HTTPException(
                422, ("INVALID_REVIEW", "Cần xác nhận đúng hình thức ghi nhận.")
            )
        raw = read_photo(file)
        ai = reviews.resolve(ticket, r.sid, raw) if ticket else None
        if plant_id:
            r.get(Plant, plant_id)
        with decode_image(raw) as im:
            im.thumbnail((1280, 1280))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
        r.owner()
        record = Record(
            id=uid(),
            owner=r.sid,
            plant_id=plant_id or None,
            status=ai["prediction_status"] if ai else "MANUAL",
            ticket=hashlib.sha256(ticket.encode()).hexdigest() if ticket else None,
            version=ai["model"]["version"] if ai else None,
            top=LABELS.index(ai["predicted_class"]) if ai else None,
            inference_ms=ai["inference_ms"] if ai else None,
        )
        r.db.add(record)
        try:
            r.db.flush()
        except IntegrityError:
            raise HTTPException(409) from None
        add_comment(r, record, action, label, note)
        if ai:
            r.db.add_all(
                Score(prediction_id=record.id, class_id=i, value=ai["probabilities"][k])
                for i, k in enumerate(LABELS)
            )
        r.db.flush()
        try:
            # DB và kho ảnh không chung giao dịch. Nếu lưu lỗi, thử xóa ảnh bù.
            r.files.access("POST", record.id, buf.getvalue())
            r.db.commit()
        except Exception:
            r.db.rollback()
            r.files.access("DELETE", record.id)
            raise
        response.headers["Location"] = "/api/v1/predictions/" + record.id
        return envelope(r.request, r.view(record))

    @api.get("/predictions/{id}", response_model=ApiResponse[Detail])
    def detail(id: str, r: DB):
        return envelope(r.request, r.view(r.get(Record, id), True))

    @api.delete("/predictions/{id}", status_code=204)
    def remove(id: str, r: DB):
        row = r.get(Record, id)
        r.db.delete(row)
        r.db.flush()
        r.files.access("DELETE", row.id)
        r.db.commit()
        return Response(status_code=204)

    @api.get("/predictions/{id}/feedback", response_model=Page[CommentView])
    def feedback(id: str, r: DB, page: Number = 1, page_size: Size = 20):
        return r.page(r.comments(r.get(Record, id).id), page, page_size, comment_view)

    @api.post(
        "/predictions/{id}/feedback",
        response_model=ApiResponse[CommentView],
        status_code=201,
    )
    def comment(id: str, data: Comment, response: Response, r: DB):
        c = add_comment(r, r.get(Record, id), **data.model_dump())
        r.db.commit()
        response.headers["Location"] = "/api/v1/predictions/" + id + "/feedback#" + c.id
        return envelope(r.request, comment_view(c))

    app.include_router(api)
