import { useState } from "react";
import { title, CLASS_NAMES, percent } from "../frontend/src/diseases";
import { useEffect } from "react";
import { request } from "./request";
function Waiting({ error }) {
  return <p role="status">{error || "Đang tải…"}</p>;
}
function useLoad(path) {
  const [state, set] = useState({});
  useEffect(() => {
    let live = true;
    request("/api/v1" + path)
      .then((data) => {
        if (live) set({ data, path });
      })
      .catch((e) => {
        if (live) set({ error: e.message, path });
      });
    return () => {
      live = false;
    };
  }, [path]);
  return state.path === path ? state : {};
}
const pct = (v) =>
  (100 * v).toLocaleString("vi-VN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }) + "%";
const num = (v, n = 5) => v.toFixed(n).replace(".", ",");
function Plot({ rows, field, epoch }) {
  const values = rows.map((r) => r[field]),
    min = Math.min(...values),
    max = Math.max(...values),
    f = field === "loss" ? (v) => num(v, 4) : pct;
  const points = values.map((v, i) => [
    90 + (300 * i) / Math.max(1, rows.length - 1),
    160 - (115 * (v - min)) / (max - min || 1),
  ]);
  return (
    <article>
      <b>{field === "loss" ? "Loss huấn luyện" : "Macro-F1 Validation"}</b>
      <svg viewBox="0 0 435 208" role="img" aria-label={field}>
        <path d="M70 20V175H420" stroke="#82958b" fill="none" />
        {[max, (max + min) / 2, min].map((v, i) => (
          <g key={i}>
            <path d={"M70 " + (45 + i * 57.5) + "H420"} stroke="#dae6dd" />
            <text x="1" y={50 + i * 57.5} fontSize="13">
              {f(v)}
            </text>
          </g>
        ))}
        <polyline
          points={points.map((p) => p.join(",")).join(" ")}
          stroke="#35a364"
          strokeWidth="3"
          fill="none"
        />
        {points.map(([x, y], i) => (
          <g key={i} fill={rows[i].epoch === epoch ? "#aa4912" : "#093c30"}>
            <circle cx={x} cy={y} r={rows[i].epoch === epoch ? 7 : 4} />
            <text x={x} y={y - 13} fontSize="13" textAnchor="middle">
              {f(values[i])}
            </text>
            <text textAnchor="middle" x={x} y="196" fontSize="14">
              {rows[i].epoch === epoch ? "★ " : ""}
              {rows[i].epoch}
            </text>
          </g>
        ))}
      </svg>
      <small>Epoch · ★ lần được chọn</small>
    </article>
  );
}
const tabs = {
  dataset: "Dữ liệu",
  models: "So sánh mô hình",
  training: "Huấn luyện",
  ablation: "Ablation",
  errors: "Phân tích lỗi",
};
function Table({ rows, aux = false, refRow }) {
  const [sorted, sort] = useState(false);
  if (sorted) rows = [...rows].sort((a, b) => b.macro_f1 - a.macro_f1);
  return (
    <div className="table" tabIndex={0}>
      <table>
        <thead>
          <tr>
            <th>Mã</th>
            <th>{aux ? "Thiết lập" : "Kiến trúc"}</th>
            <th>Epoch</th>
            <th>Đúng</th>
            <th>Accuracy</th>
            <th>
              <button onClick={() => sort(!sorted)}>
                Macro-F1 {sorted ? "↓" : "↕"}
              </button>
            </th>
            {refRow && <th>Δ điểm %</th>}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.run} className={r.run === "M2" ? "chosen" : ""}>
              <th>{r.run}</th>
              <td>{aux ? r.setting : r.architecture}</td>
              <td>{r.epoch}</td>
              <td>
                {r.correct}/{r.n}
              </td>
              <td>{pct(r.accuracy)}</td>
              <td>
                <b>{pct(r.macro_f1)}</b>
              </td>
              {refRow && (
                <td>
                  {((r.macro_f1 - refRow.macro_f1) * 100).toLocaleString(
                    "vi-VN",
                    {
                      signDisplay: "exceptZero",
                      minimumFractionDigits: 2,
                      maximumFractionDigits: 2,
                    },
                  )}
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
function SelectRun({ list, value, change }) {
  return (
    <label>
      Cấu hình
      <select value={value} onChange={(e) => change(e.target.value)}>
        {Object.keys(list).map((k) => (
          <option key={k}>{k}</option>
        ))}
      </select>
    </label>
  );
}
function Comparison() {
  const { data, error } = useLoad("/experiments/comparison");
  const [i, set] = useState(0);
  if (!data) return <Waiting error={error} />;
  const sample = data.results[i];
  return (
    <article className="stack">
      <h2>Đối chiếu cùng một ảnh</h2>
      <label>
        Mã ảnh Validation
        <select value={i} onChange={(e) => set(+e.target.value)}>
          {data.results.map((s, j) => (
            <option key={j} value={j}>
              {s.sample_id} · {title(CLASS_NAMES[s.truth])}
            </option>
          ))}
        </select>
      </label>
      <div className="sample">
        {Object.entries(sample.predictions).map(([run, k]) => (
          <span className={k === sample.truth ? "" : "wrong"} key={run}>
            {run} · {title(CLASS_NAMES[k])}
          </span>
        ))}
      </div>
      <small>{data.source} · 408 ảnh. Màu cam đánh dấu dự đoán sai.</small>
    </article>
  );
}
function Content({ tab, d, models }) {
  const [run, set] = useState("M2");
  const selected = models.find((m) => m.run === run),
    ulp = models.find((m) => m.run === "ULP"),
    stage = models.filter((m) => m.run.startsWith("M")),
    direct = models.filter((m) => !m.run.startsWith("M"));
  const matrix = tab === "errors" ? d[run] : null,
    wrong = matrix && matrix.flat().reduce((s, n, i) => (i % 5 ? s + n : s), 0);
  const pairs =
    matrix &&
    matrix
      .flatMap((row, i) =>
        row.map((v, j) => ({ i, j, total: i < j ? v + matrix[j][i] : -1 })),
      )
      .sort((a, b) => b.total - a.total);
  const pair = pairs?.[0];
  if (tab === "dataset")
    return (
      <>
        <h2>PlantVillage · Lá cà chua</h2>
        <p>
          {(
            Object.values(d.split).reduce((a, b) => a + b) + d.test
          ).toLocaleString("vi-VN")}{" "}
          ảnh · Huấn luyện {d.split.train.toLocaleString("vi-VN")} · Validation{" "}
          {d.split.model + d.split.cal + d.split.threshold} · Test nội bộ{" "}
          {d.test} (kết quả trong báo cáo S8)
        </p>
        <div className="stats">
          {Object.entries(d.split).map(([k, v], i) => (
            <article key={k}>
              <small>
                {["Huấn luyện", "Chọn mô hình", "Hiệu chỉnh", "Chọn ngưỡng"][i]}
              </small>
              <strong>{v}</strong>ảnh
            </article>
          ))}
        </div>
        <div className="grid library">
          <article className="stack">
            <h2>Validation chọn mô hình · 408 ảnh</h2>
            {d.counts.map((n, i) => (
              <div key={i} className="bar">
                {title(CLASS_NAMES[i])}
                <meter value={n} max={Math.max(...d.counts)} />
                {n}
              </div>
            ))}
          </article>
          <article className="stack">
            <h2>Hiệu chỉnh M2 · ECE 10 khoảng</h2>
            <p>
              Tập hiệu chỉnh ({d.split.cal} ảnh) · {num(d.cal_ece[0])} →{" "}
              {num(d.cal_ece[1])}
            </p>
            <p>
              Trên 204 ảnh chọn ngưỡng, ECE giảm từ {num(d.before.ece)} xuống{" "}
              {num(d.after.ece)}.
            </p>
            <p>
              Nhiệt độ T = {num(d.temperature, 4)} · Ngưỡng{" "}
              {percent(d.threshold)}
            </p>
            <small>
              Năm thẻ này chỉ trình bày Validation. Test và ảnh ngoài đã được đánh giá riêng trong S8.
            </small>
          </article>
        </div>
      </>
    );
  if (tab === "models")
    return (
      <>
        <h2>10 CNN và ULP · 408 ảnh chung</h2>
        <p>Chỉ huấn luyện đầu phân loại. ULP dùng UniRepLKNet-A.</p>
        <p>
          {[...direct].sort((a, b) => b.macro_f1 - a.macro_f1)[0].run} đứng đầu
          nhóm so sánh trực tiếp theo Macro-F1.
        </p>
        <Bars rows={direct} />
        <Table rows={direct} />
        <h2>Tiếp tục học từ ULP</h2>
        <p>M2 được chọn trong nhóm M0–M3 theo Macro-F1.</p>
        <Bars rows={stage} />
        <Table rows={stage} aux />
        <Comparison />
      </>
    );
  if (tab === "ablation")
    return (
      <>
        <h2>Can thiệp Stage 4 · 408 ảnh</h2>
        <p>
          A0 dùng lại M2. A1 bỏ SE, A2 bỏ GRN, A3 bỏ khối cuối. Mỗi nhánh học
          tiếp từ ULP.
        </p>
        <Table
          rows={[
            { ...selected, run: "A0", setting: "M2" },
            ...d.runs.filter((v) => /^A\d/.test(v.run)),
          ]}
          aux
          refRow={selected}
        />
        <h2>Độ nhạy khi thay đổi cấu hình ULP</h2>
        <p>Mốc so sánh · ULP</p>
        <Table
          rows={[ulp, ...d.runs.filter((v) => !/^A\d/.test(v.run))]}
          aux
          refRow={ulp}
        />
        <h2>R0 · Validation riêng 816 ảnh</h2>
        <p>Không dùng để chọn M2.</p>
        <Table rows={[d.legacy]} />
      </>
    );
  return (
    <>
      <SelectRun list={d} value={run} change={set} />
      {tab === "training" ? (
        <>
          <div className="plots">
            {["loss", "macro_f1"].map((field) => (
              <Plot
                key={field}
                field={field}
                rows={d[run]}
                epoch={selected.epoch}
              />
            ))}
          </div>
          <div className="table" tabIndex={0}>
            <table>
              <thead>
                <tr>
                  <th>Epoch</th>
                  <th>Loss huấn luyện</th>
                  <th>Macro-F1 Validation · {selected.n} ảnh</th>
                </tr>
              </thead>
              <tbody>
                {d[run].map((r) => (
                  <tr
                    key={r.epoch}
                    className={r.epoch === selected.epoch ? "chosen" : ""}
                  >
                    <th>
                      {r.epoch} {r.epoch === selected.epoch ? "★ Đã chọn" : ""}
                    </th>
                    <td>{num(r.loss)}</td>
                    <td>{pct(r.macro_f1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <>
          <h2>Ma trận nhầm lẫn · 408 ảnh</h2>
          <p>
            {selected.correct} đúng · {wrong} sai. Cặp nhầm nhiều nhất là{" "}
            {title(CLASS_NAMES[pair.i])} và {title(CLASS_NAMES[pair.j])} (
            {pair.total}/{wrong}, {pct(pair.total / wrong)}). Hàng là nhãn đúng,
            cột là dự đoán. {d[run][1][2]} ảnh đốm vòng bị nhầm thành sương mai
            và {d[run][2][1]} ảnh nhầm theo chiều ngược lại.
          </p>
          <div className="table" tabIndex={0}>
            <table>
              <thead>
                <tr>
                  <th>Nhãn</th>
                  {CLASS_NAMES.map((k) => (
                    <th key={k}>{title(k)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {d[run].map((row, i) => (
                  <tr key={i}>
                    <th>{title(CLASS_NAMES[i])}</th>
                    {row.map((n, j) => (
                      <td
                        key={j}
                        className={i === j ? "chosen" : n ? "wrong" : ""}
                      >
                        {n}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
}
function Bars({ rows }) {
  return (
    <div className="rank" tabIndex={0} aria-label="Macro-F1">
      {rows.map((r) => (
        <div key={r.run}>
          {pct(r.macro_f1)}
          <i
            style={{
              height: r.macro_f1 * 95,
              background: r.run === "M2" ? "#093c30" : "",
            }}
          />
          {r.run}
        </div>
      ))}
    </div>
  );
}
export default function Lab() {
  const [tab, set] = useState("dataset");
  const { data: all, error: bad } = useLoad("/experiments/models");
  const { data, error } = useLoad("/experiments/" + tab);
  return (
    <section className="stack lab">
      <h1>Validation đã lưu</h1>
        <details><summary>Đánh giá cuối · S8</summary><p>{"D1 Test · 820 ảnh, số đúng của từng mô hình. B08 794, ULP 752, M0 754, M1 751, M2 762, M3 765. M2 đã chọn từ Validation. ECE Test 0.03466 → 0.03676. Ngưỡng 0.55 cho 812 OK, 51 sai trong nhóm OK. D2 đúng 13/40. D3 chấp nhận nhầm 35/40. Khả năng tổng quát hóa còn hạn chế. D4 đổi lớp 3/14 cặp, nhãn chưa xác minh. Xem Evidence/S8/index.html."}</p></details>
      <small>Mốc 30/12/2026 · D1 PlantVillage</small>
      <div className="tabs">
        {Object.entries(tabs).map(([k, v]) => (
          <button
            key={k}
            aria-pressed={tab === k}
            onClick={(e) => {
              set(k);
              e.currentTarget.scrollIntoView({
                block: "nearest",
                inline: "nearest",
              });
            }}
          >
            {v}
          </button>
        ))}
      </div>
      {data && all ? (
        <>
          <details>
            <summary>Nguồn số liệu</summary>
            {data.source} · {data.version}
          </details>
          <Content key={tab} tab={tab} d={data.results} models={all.results} />
        </>
      ) : (
        <Waiting error={error || bad} />
      )}
    </section>
  );
}
