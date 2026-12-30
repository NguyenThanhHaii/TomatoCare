import { createRoot } from "react-dom/client";
import { useEffect, useState, useRef } from "react";
import { CLASS_NAMES, title, percent } from "../frontend/src/diseases";
import { LeafMark, LeafIllustration } from "../frontend/src/Leaves";

import "@fontsource/be-vietnam-pro/400.css";
import "@fontsource/be-vietnam-pro/600.css";
import "@fontsource/be-vietnam-pro/700.css";
import "../frontend/src/styles.css";
import "../frontend/src/garden.css";
import "./metrics.css";
import "./lab.css";
import { useAnalysis, Progress, Frame } from "../frontend/src/analysis";
import Lab from "./Lab";
import { request } from "./request";

const models = [
  "M2",
  "B01",
  "B02",
  "B03",
  "B04",
  "B05",
  "B06",
  "B07",
  "B08",
  "B09",
  "B10",
];
function Board({ data }) {
  const [open, set] = useState("");
  return (
    <section className="board">
      <div className="row">
        <h2>Kết quả trực tiếp</h2>
        <b>
          {data
            ? data.success +
              "/11 thành công · " +
              data.wall_ms.toFixed(1) +
              " ms"
            : "Chưa chạy"}
        </b>
      </div>
      <div className="table" tabIndex={0}>
        <table>
          <thead>
            <tr>
              <th>Mô hình</th>
              <th>Gợi ý</th>
              <th>Điểm</th>
              <th>ms</th>
            </tr>
          </thead>
          <tbody>
            {models.map((id, i) => {
              const v = data?.rows[i];
              return (
                <Row
                  key={id}
                  id={id}
                  v={v}
                  open={open === id}
                  toggle={() => set(open === id ? "" : id)}
                />
              );
            })}
          </tbody>
        </table>
      </div>
      {data && (
        <div className="votes">
          <b>Phân bố phiếu ({data.success})</b>
          {CLASS_NAMES.map((k) => (
            <span key={k}>
              {title(k)} <b>{data.votes[k]}</b>
            </span>
          ))}
        </div>
      )}
      <small>
        M2 đã hiệu chỉnh. Không xếp hạng mô hình theo điểm của một ảnh. Chọn một
        dòng để xem bốn điểm.
      </small>
    </section>
  );
}
function Row({ id, v, open, toggle }) {
  return (
    <>
      <tr className={id === "M2" ? "chosen" : ""}>
        <th>
          <button
            disabled={!v || !!v.error}
            aria-expanded={open}
            onClick={toggle}
          >
            {id} {v?.architecture?.replaceAll("_", " ")}{" "}
            {v && !v.error && (open ? "−" : "+")}
          </button>
        </th>
        {v?.error ? (
          <td colSpan="3" className="wrong">
            {v.error === "MODEL_UNAVAILABLE"
              ? "Thiếu mô hình · chạy prepare.ps1"
              : "Lỗi suy luận"}
          </td>
        ) : (
          <>
            <td>{v ? title(v.predicted_class) : "—"}</td>
            <td>{v ? percent(v.confidence) : "—"}</td>
            <td>{v ? v.inference_ms.toFixed(1) : "—"}</td>
          </>
        )}
      </tr>
      {open && v && !v.error && (
        <tr>
          <td colSpan="4">
            <div className="votes">
              {CLASS_NAMES.map((k) => (
                <span key={k}>
                  {title(k)} {percent(v.probabilities[k])}
                </span>
              ))}
              {id === "M2" &&
                (v.prediction_status === "OK"
                  ? "Đạt ngưỡng gợi ý"
                  : "Chưa chắc chắn")}
            </div>
          </td>
        </tr>
      )}
    </>
  );
}
function Live() {
  const [file, setFile] = useState(null),
    [src, setSrc] = useState(""),
    [valid, ready] = useState(false),
    [error, fail] = useState(""),
    [data, set] = useState(),
    [status, health] = useState(null);
  const input = useRef(),
    job = useAnalysis();
  useEffect(() => {
    let live = true,
      t;
    const poll = async () => {
      try {
        const r = await request("/health");
        if (live) {
          health(r);
          if (r.state === "warming") t = setTimeout(poll, 900);
        }
      } catch {
        if (live) fail("Máy chủ chưa sẵn sàng.");
      }
    };
    poll();
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, []);
  useEffect(() => {
    if (!file) {
      setSrc("");
      return;
    }
    const url = URL.createObjectURL(file);
    setSrc(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  function select(e) {
    const f = e.target.files?.[0];
    e.target.value = "";
    if (!f) return;
    job.cancel();
    set(null);
    fail("");
    ready(false);
    if (
      !["image/jpeg", "image/png"].includes(f.type) ||
      !f.size ||
      f.size > 10485760 ||
      !/[.](png|jpe?g)$/i.test(f.name)
    ) {
      setFile(null);
      fail("Chọn JPG hoặc PNG tối đa 10 MiB.");
      return;
    }
    setFile(f);
  }
  function run() {
    set(null);
    fail("");
    const body = new FormData();
    body.append("file", file);
    job.run(
      (signal) => request("/compare", { method: "POST", body, signal }),
      set,
      (e) => fail(e.message),
    );
  }
  return (
    <>
      <div className="row heading">
        <h1>So sánh trên cùng một ảnh</h1>
        <small>
          Chạy trên máy này ·{" "}
          {status?.state === "ready"
            ? "11 mô hình sẵn sàng"
            : status?.state === "partial"
              ? status.available.length + "/11 sẵn sàng · kiểm tra prepare.ps1"
              : status?.state === "failed"
                ? "Kiểm tra prepare.ps1"
                : "Đang nạp mô hình"}
        </small>
      </div>
      <div className="live">
        <section className="stack panel">
          <input
            hidden
            type="file"
            accept="image/jpeg,image/png"
            onChange={select}
            ref={input}
          />
          {src ? (
            <Frame
              key={src}
              src={src}
              job={job}
              onError={() => fail("Không đọc được ảnh.")}
              onLoad={(e) => {
                const im = e.target;
                if (im.naturalWidth * im.naturalHeight > 2e7)
                  fail("Ảnh vượt 20 MP.");
                else ready(true);
              }}
            />
          ) : (
            <div className="placeholder">
              <LeafIllustration />
              <small>JPG hoặc PNG · Tối đa 10 MiB, 20 MP</small>
            </div>
          )}
          {error && <p role="alert">{error}</p>}
          {job.phase ? (
            <Progress job={job} />
          ) : (
            <button
              className="button primary"
              disabled={!valid || !status?.available?.length}
              onClick={run}
            >
              Chạy 11 mô hình
            </button>
          )}
          <button
            className="button secondary"
            onClick={() => input.current.click()}
          >
            {file ? "Chọn ảnh khác" : "Chọn ảnh"}
          </button>
          <small>
            Ảnh chỉ dùng trong lượt so sánh này. Phiếu thể hiện số mô hình chọn
            từng lớp.
          </small>
        </section>
        <Board data={data} />
      </div>
    </>
  );
}
function App() {
  const [saved, set] = useState(false);
  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <span className="brand-icon">
            <LeafMark />
          </span>
          TomatoCare Lab
        </div>
        <div className="choices">
          <button aria-pressed={!saved} onClick={() => set(false)}>
            So sánh ảnh mới
          </button>
          <button aria-pressed={saved} onClick={() => set(true)}>
            Kết quả thực nghiệm
          </button>
        </div>
      </header>
      <main>{saved ? <Lab /> : <Live />}</main>
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
