import { useEffect, useState } from "react";
import { Trash2, Plus, ArrowLeft, Sprout, Pencil } from "lucide-react";
import { api } from "./api";
import { title, CLASS_NAMES, percent } from "./diseases";
import { Scores } from "./App";
export function useLoad(path, refresh = 0) {
  const [state, set] = useState({});
  useEffect(() => {
    if (!path) return;
    let live = true;
    set({});
    api(path)
      .then((v) => {
        if (live) set({ ...v, path });
      })
      .catch((e) => {
        if (live) set({ error: e.message, path });
      });
    return () => {
      live = false;
    };
  }, [path, refresh]);
  return state.path === path ? state : {};
}
export function Waiting({ error }) {
  return error ? <p role="alert">{error}</p> : <p role="status">Đang tải…</p>;
}
function PlantSelect({ value, onChange, all = false, onList }) {
  const [list, setList] = useState([]),
    [error, setError] = useState("");
  const [adding, setAdding] = useState(false),
    [name, setName] = useState(""),
    [busy, setBusy] = useState(false);
  async function add() {
    setBusy(true);
    setError("");
    try {
      const { data } = await api("/plants", "POST", { name });
      setList((old) => [data, ...old]);
      onChange(data.id);
      setName("");
      setAdding(false);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    let live = true;
    async function load() {
      let more = true,
        page = 1,
        items = [];
      while (more && live) {
        const r = await api("/plants?page_size=100&page=" + page++);
        items = items.concat(r.data);
        more = r.meta.pagination.has_next;
      }
      if (live) {
        setList(items);
        onList?.(items);
      }
    }
    load().catch((e) => {
      if (live) setError(e.message);
    });
    return () => {
      live = false;
    };
  }, []);
  return (
    <div>
      <label>
        {all ? "Lọc theo cây" : "Lưu theo cây"}
        <select value={value} onChange={(e) => onChange(e.target.value)}>
          <option value="">{all ? "Tất cả cây" : "Không gắn cây"}</option>
          {list.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </select>
      </label>
      {!all &&
        (!adding ? (
          <button
            type="button"
            className="link"
            onClick={() => setAdding(true)}
          >
            + Thêm cây mới
          </button>
        ) : (
          <div className="row">
            <input
              aria-label="Tên cây mới"
              placeholder="Tên cây mới"
              value={name}
              maxLength={80}
              onChange={(e) => setName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") e.preventDefault();
              }}
            />
            <button
              type="button"
              className="link"
              disabled={!name.trim() || busy}
              onClick={add}
            >
              Tạo và chọn cây
            </button>
            <button
              type="button"
              className="link"
              onClick={() => setAdding(false)}
            >
              Đóng
            </button>
          </div>
        ))}
      {error && <small role="alert">{error}</small>}
    </div>
  );
}
export function Review({
  ai,
  photo,
  plant = "",
  submit,
  cancel,
  feedback = false,
}) {
  const [action, setAction] = useState(ai ? "" : "manual"),
    [label, setLabel] = useState(""),
    [note, setNote] = useState(""),
    [pid, setPid] = useState(plant),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  async function save(e) {
    e.preventDefault();
    if (!action || busy || (action === "correct" && !label)) return;
    setBusy(true);
    setError("");
    try {
      await submit({
        action,
        label: ["manual", "correct"].includes(action) ? label : null,
        note,
        ...(!feedback && { plant_id: pid }),
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }
  const form = (
    <form className="stack" onSubmit={save}>
      <h2>
        {feedback
          ? "Thêm phản hồi"
          : ai
            ? "Kiểm tra và lưu"
            : "Ghi nhận thủ công"}
      </h2>
      {ai && (
        <>
          <p>
            AI gợi ý{" "}
            <b>
              {title(ai.predicted_class)} · {percent(ai.confidence)}
            </b>
          </p>
          <b>Bạn đánh giá thế nào về gợi ý của AI?</b>
          <div className="choices" role="group" aria-label="Đánh giá AI">
            {[
              ["confirm", "Đồng ý với AI"],
              ["correct", "Chọn nhãn khác"],
              ["unknown", "Chưa xác định"],
            ].map(([key, name]) => (
              <button
                key={key}
                type="button"
                aria-pressed={key === action}
                onClick={() => setAction(key)}
              >
                {name}
              </button>
            ))}
          </div>
        </>
      )}
      {["correct", "manual"].includes(action) && (
        <label>
          Tình trạng lá
          <select
            required={action === "correct"}
            value={label}
            onChange={(e) => setLabel(e.target.value)}
          >
            <option value="">{ai ? "Chọn nhãn đúng" : "Chưa xác định"}</option>
            {CLASS_NAMES.filter((k) => k !== ai?.predicted_class).map((k) => (
              <option key={k} value={k}>
                {title(k)}
              </option>
            ))}
          </select>
        </label>
      )}
      {!feedback && <PlantSelect value={pid} onChange={setPid} />}
      <label>
        Ghi chú
        <textarea
          value={note}
          onChange={(e) => setNote(e.target.value)}
          rows="2"
          maxLength={500}
          placeholder="Dấu hiệu quan sát được…"
        />
      </label>
      <small>
        {feedback
          ? "Phản hồi lưu riêng, không thay đổi điểm gốc."
          : "Dữ liệu gắn với cookie của trình duyệt này. Xóa cookie sẽ mất quyền truy cập."}
      </small>
      {error && <p role="alert">{error}</p>}
      {!action ? (
        <small>Chọn một đánh giá để bật nút lưu.</small>
      ) : (
        action === "correct" &&
        !label && <small>Chọn nhãn thay thế để bật nút lưu.</small>
      )}
      <button
        disabled={!action || busy || (action === "correct" && !label)}
        className="button primary"
      >
        {busy ? "Đang lưu…" : feedback ? "Lưu phản hồi" : "Xác nhận lưu"}
      </button>
      <button disabled={busy} type="button" className="link" onClick={cancel}>
        Hủy
      </button>
    </form>
  );
  return feedback ? (
    form
  ) : (
    <section className="split">
      <img className="preview-image" src={photo} alt="Lá cần kiểm tra" />
      {form}
    </section>
  );
}
const date = (s) =>
  new Date(s).toLocaleString("vi-VN", {
    dateStyle: "medium",
    timeStyle: "short",
  });
function Original({ ai }) {
  return ai ? (
    <>
      <p>
        AI gợi ý{" "}
        <b>
          {title(ai.predicted_class)} · {percent(ai.confidence)}
        </b>
      </p>
      <p>
        Trạng thái AI ·{" "}
        {ai.prediction_status === "OK" ? "Đạt ngưỡng gợi ý" : "Chưa chắc chắn"}
      </p>
    </>
  ) : (
    <p>Ghi tay</p>
  );
}
function Detail({ id, back }) {
  const [revision, refresh] = useState(0),
    [editing, edit] = useState(false);
  const path = "/predictions/" + id;
  const { data: d, error } = useLoad(path, revision);
  const comments = useLoad(path + "/feedback?page_size=100", revision);
  return (
    <section className="stack">
      <button className="link back" onClick={back}>
        <ArrowLeft size={18} />
        Lịch sử
      </button>
      {!d ? (
        <Waiting error={error} />
      ) : (
        <div className="split detail">
          <div>
            <img className="preview-image" src={d.photo} alt="Ảnh đã lưu" />
            {d.ai && <Scores data={d.ai} />}
          </div>
          <div className="stack">
            <small>{date(d.created_at)}</small>
            <h1>{title(d.review.label)}</h1>
            <Original ai={d.ai} />
            <p>
              Nhận xét của bạn · {title(d.review.label)} {d.review.note}
            </p>
            {editing ? (
              <Review
                feedback
                ai={d.ai}
                cancel={() => edit(false)}
                submit={async (v) => {
                  await api(path + "/feedback", "POST", v);
                  edit(false);
                  refresh(revision + 1);
                }}
              />
            ) : (
              <button className="button primary" onClick={() => edit(true)}>
                Thêm phản hồi
              </button>
            )}
            <h2>Nhật ký phản hồi</h2>
            {comments.data ? (
              comments.data.map((c) => (
                <article key={c.id}>
                  <small>{date(c.created_at)}</small>
                  <h3>{title(c.label)}</h3>
                  <p>{c.note}</p>
                </article>
              ))
            ) : (
              <Waiting error={comments.error} />
            )}
          </div>
        </div>
      )}
    </section>
  );
}
export function Garden({ screen, plant, go }) {
  const plants = screen === "plants";
  const [names, index] = useState([]);
  const [page, setPage] = useState(1),
    [editing, setEditing] = useState(null),
    [detail, setDetail] = useState(""),
    [failure, fail] = useState(""),
    [busy, setBusy] = useState(false);
  const { data, meta, error } = useLoad(
    (plants ? "/plants" : "/predictions") +
      "?page=" +
      page +
      "&page_size=9" +
      (plant ? "&plant_id=" + plant : ""),
  );
  async function change(id, method, body) {
    if (busy) return;
    setBusy(true);
    fail("");
    try {
      await api(
        (plants ? "/plants" : "/predictions") + (id ? "/" + id : ""),
        method,
        body,
      );
      go(screen, plant);
    } catch (e) {
      fail(e.message);
    } finally {
      setBusy(false);
    }
  }
  if (detail) return <Detail id={detail} back={() => setDetail("")} />;
  return (
    <section className="stack">
      <div className="row">
        <h1>{plants ? "Cây của tôi" : "Lịch sử"}</h1>
        {plants
          ? data?.length > 0 &&
            !editing && (
              <button className="link" onClick={() => setEditing({})}>
                <Plus />
                Thêm cây
              </button>
            )
          : (data?.length > 0 || !!plant) && (
              <PlantSelect
                value={plant}
                onChange={(id) => go("history", id)}
                all
                onList={index}
              />
            )}
      </div>
      <small>
        Dữ liệu gắn với cookie của trình duyệt này. Xóa cookie sẽ mất quyền truy
        cập.
      </small>
      {failure && <p role="alert">{failure}</p>}
      {editing && (
        <form
          key={editing.id || "new"}
          className="panel stack"
          onSubmit={(e) => {
            e.preventDefault();
            change(
              editing.id,
              editing.id ? "PATCH" : "POST",
              Object.fromEntries(new FormData(e.target)),
            );
          }}
        >
          <label>
            Tên cây
            <input
              name="name"
              defaultValue={editing.name}
              required
              maxLength={80}
              autoFocus
            />
          </label>
          <label>
            Ghi chú
            <input name="note" maxLength={500} defaultValue={editing.note} />
          </label>
          <div className="row">
            <button disabled={busy} className="button primary">
              Lưu cây
            </button>
            <button
              type="button"
              className="link"
              onClick={() => setEditing(null)}
            >
              Hủy
            </button>
          </div>
        </form>
      )}
      {!data ? (
        <Waiting error={error} />
      ) : !data.length ? (
        !editing && (
          <div className="panel empty">
            <Sprout size={38} />
            <h2>
              {plants ? "Bạn chưa thêm cây nào" : "Chưa có lần kiểm tra nào"}
            </h2>
            <button
              className="link"
              onClick={() => (plants ? setEditing({}) : go("upload", plant))}
            >
              {plants ? "Thêm cây" : "Chọn ảnh lá"}
            </button>
          </div>
        )
      ) : (
        <>
          <div className={plants ? "grid" : "history-list"}>
            {data.map((v) => (
              <article className="stack" key={v.id}>
                <small>{date(v.created_at)}</small>
                {plants ? (
                  <>
                    <h2>{v.name}</h2>
                    <p>{v.note}</p>
                  </>
                ) : (
                  <>
                    <div>
                      <b>
                        {names.find((p) => p.id === v.plant_id)?.name ||
                          (!v.plant_id ? "Không gắn cây" : "")}
                      </b>
                      <Original ai={v.ai} />
                    </div>
                    <div>
                      <small>Nhận xét của bạn</small>
                      <h2>{title(v.review.label)}</h2>
                      <p>{v.review.note}</p>
                    </div>
                  </>
                )}
                <div className="row">
                  <button
                    className="link"
                    onClick={() =>
                      plants ? go("history", v.id) : setDetail(v.id)
                    }
                  >
                    {plants ? "Lịch sử cây" : "Xem chi tiết"}
                  </button>
                  {plants && (
                    <button className="link" onClick={() => go("upload", v.id)}>
                      Kiểm tra lá
                    </button>
                  )}
                  {plants && (
                    <button
                      className="link"
                      aria-label="Sửa cây"
                      onClick={() => setEditing(v)}
                    >
                      <Pencil size={18} />
                    </button>
                  )}
                  <button
                    className="link danger"
                    aria-label="Xóa"
                    disabled={busy}
                    onClick={() => {
                      if (
                        confirm(
                          plants
                            ? "Xóa cây và giữ lại lịch sử?"
                            : "Xóa bản ghi, ảnh và toàn bộ phản hồi?",
                        )
                      )
                        change(v.id, "DELETE");
                    }}
                  >
                    <Trash2 size={18} />
                  </button>
                </div>
              </article>
            ))}
          </div>
          {meta.pagination.total_pages > 1 && (
            <div className="row">
              <button
                className="link"
                disabled={page === 1}
                onClick={() => setPage(page - 1)}
              >
                Trước
              </button>
              Trang {page} / {meta.pagination.total_pages}
              <button
                className="link"
                disabled={!meta.pagination.has_next}
                onClick={() => setPage(page + 1)}
              >
                Tiếp
              </button>
            </div>
          )}
        </>
      )}
    </section>
  );
}
export function Library() {
  const { data, error } = useLoad("/diseases");
  return (
    <section className="stack">
      <h1>Thư viện bệnh lá</h1>
      <p>
        Đối chiếu cả hai mặt lá. Nếu dấu hiệu không rõ, hãy nhờ cán bộ nông
        nghiệp kiểm tra.
      </p>
      <div className="grid library">
        {data ? (
          data.map((d) => (
            <article className="stack" key={d.id}>
              <img className="leaf-example" width="144" height="144" src={`/library/${d.label.replaceAll(" ", "_")}.jpg`} alt={`Ảnh minh họa · ${d.title}`} />
              <div>
                <h2>{d.title}</h2>
                <small>{d.label}</small>
              </div>
              <p>{d.signs}</p>
              <details className="care" open={window.innerWidth > 800}>
                <summary>Chăm sóc</summary>
                <p>{d.care}</p>
              </details>
            </article>
          ))
        ) : (
          <Waiting error={error} />
        )}
      </div>
      <a href="/library/credits.txt" target="_blank" rel="noopener">Ảnh PlantVillage · Nguồn và giấy phép CC BY-NC-SA 4.0</a>
    </section>
  );
}
