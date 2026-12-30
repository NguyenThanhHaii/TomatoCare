import { useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  Camera,
  Image as ImageIcon,
  BookOpen,
  Sprout,
  History,
  ScanLine,
  ShieldCheck,
  RefreshCw,
} from "lucide-react";
import { LeafIllustration, LeafMark } from "./Leaves";
import { api, predict, validateFile } from "./api";
import { CLASS_NAMES, title, percent } from "./diseases";
import { Garden, Review, Library, useLoad } from "./Garden";
import { useCamera, CameraPanel } from "./Camera";
import { useAnalysis, Progress, Frame } from "./analysis";

const nav = [
  ["upload", "Nhận diện", ScanLine],
  ["plants", "Cây của tôi", Sprout],
  ["history", "Lịch sử", History],
  ["library", "Thư viện", BookOpen],
];

export function Scores({ data }) {
  const uncertain = data.prediction_status === "UNCERTAIN";
  return (
    <div className="predictions-card">
      <h2>Điểm của bốn lớp</h2>
      <ul>
        {[...CLASS_NAMES]
          .sort((a, b) => data.probabilities[b] - data.probabilities[a])
          .map((k, i) => (
            <li key={k}>
              <span>{title(k)}</span>
              <div className="probability-track">
                <span
                  className={"probability-fill color-" + i}
                  style={{ width: 100 * data.probabilities[k] + "%" }}
                />
              </div>
              <b>{percent(data.probabilities[k])}</b>
            </li>
          ))}
      </ul>
      <details className="model-info">
        <summary>Thông tin mô hình</summary>
        <small>
          {data.model.name} · {data.model.version} ·{" "}
          {Math.round(data.inference_ms)} ms
          <br />
          {data.threshold == null
            ? "Chưa có ngưỡng"
            : "Ngưỡng " + percent(data.threshold)}{" "}
          · {uncertain ? "Cần kiểm tra" : "Đạt ngưỡng gợi ý"}
        </small>
      </details>
    </div>
  );
}

function Result({ data, photo, review, reset, capture }) {
  const { data: guide } = useLoad("/diseases");
  const zoom = useRef(null);
  const uncertain = data.prediction_status === "UNCERTAIN";
  const top = [...CLASS_NAMES]
    .sort((a, b) => data.probabilities[b] - data.probabilities[a])
    .slice(0, 2);
  return (
    <section className="result-screen split">
      <div className="stack">
        <div
          className={
            "detection-card " + (uncertain ? "unsure" : "healthy-card")
          }
        >
          <button
            aria-label="Phóng to ảnh"
            onClick={() => zoom.current.showModal()}
          >
            <img src={photo} alt="Lá đã phân tích" />
          </button>
          <div>
            <span className="disease-label">
              {uncertain ? "Chưa chắc chắn" : "AI gợi ý"}
            </span>
            <h2>{title(top[0])}</h2>
            <p>{percent(data.confidence)}</p>
          </div>
        </div>
        <p>
          {uncertain ? "Nên chụp lại lá hoặc chọn chưa xác định. " : ""}AI chỉ
          so sánh bốn lớp. Điểm cao không xác nhận ảnh là lá cà chua hay kết
          luận bệnh.
        </p>
        <button className="button primary" onClick={review}>
          Kiểm tra và lưu <ArrowRight />
        </button>
        <div className="row">
          <button className="link" onClick={capture}>
            <Camera size={18} />
            Chụp lại
          </button>
          <button className="link" onClick={reset}>
            Chọn ảnh khác
          </button>
        </div>
      </div>
      <div className="stack">
        <Scores data={data} />
        <h2>Đối chiếu với lá thật</h2>
        {top.map((k, i) => {
          const g = guide?.find((v) => v.label === k);
          return (
            g && (
              <details className="care" key={k} open={!i}>
                <summary>
                  {g.title} · {g.label}
                </summary>
                <p>{g.signs}</p>
                <p>{g.care}</p>
              </details>
            )
          );
        })}
      </div>
      <dialog ref={zoom}>
        <img src={photo} alt="Lá phóng to" />
        <button className="link" onClick={() => zoom.current.close()}>
          Đóng
        </button>
      </dialog>
    </section>
  );
}
export default function App() {
  const [screen, setScreen] = useState("upload"),
    [file, setFile] = useState(null),
    [photo, setPhoto] = useState(""),
    [result, setResult] = useState(null),
    [error, setError] = useState(""),
    [plant, setPlant] = useState(""),
    [revision, setRevision] = useState(0);
  const upload = useRef(),
    camera = useCamera(),
    job = useAnalysis(),
    [valid, ready] = useState(false),
    main = useRef();
  useEffect(() => {
    if (!file) {
      setPhoto("");
      return;
    }
    const url = URL.createObjectURL(file);
    setPhoto(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  useEffect(() => {
    main.current.focus();
    window.scrollTo(0, 0);
  }, [screen, revision, !!camera.view]);
  function cancel() {
    job.cancel();
    camera.close();
  }
  function go(page, id = "") {
    cancel();
    setError("");
    setScreen(page);
    setResult(null);
    setFile(null);
    setPlant(id);
    setRevision((v) => v + 1);
  }
  function choose(event) {
    const f = event.target.files[0];
    event.target.value = "";
    useFile(f);
  }
  function useFile(f) {
    if (!f) return;
    ready(false);
    try {
      validateFile(f);
      cancel();
      setError("");
      setResult(null);
      setFile(f);
      setScreen("preview");
    } catch (e) {
      go("upload");
      setError(e.message);
    }
  }
  function analyze() {
    setError("");
    setScreen("preview");
    job.run(
      (signal) => predict(file, signal),
      (d) => {
        setResult(d);
        setScreen("result");
      },
      (e) => {
        if (e.fileError) {
          go("upload", plant);
          setError(e.message + " Hãy chọn lại ảnh.");
        } else {
          setScreen("fallback");
          setError(e.message);
        }
      },
    );
  }
  function capture() {
    job.cancel();
    camera.open();
  }
  const navKey = nav.some(([key]) => key === screen) ? screen : "upload";
  return (
    <div className={"app-shell screen-" + screen}>
      <input
        ref={upload}
        type="file"
        accept="image/jpeg,image/png"
        aria-label="Ảnh từ máy"
        onChange={choose}
        hidden
      />

      <header className="app-header">
        <button className="brand" onClick={() => go("upload")}>
          <span className="brand-icon">
            <LeafMark />
          </span>
          TomatoCare
        </button>
        <nav>
          {nav.map(([key, label, Icon]) => (
            <button
              key={key}
              aria-current={navKey === key ? "page" : undefined}
              onClick={() => go(key)}
            >
              <Icon size={19} />
              {label}
            </button>
          ))}
        </nav>
      </header>
      <main tabIndex={-1} ref={main}>
        {camera.view ? (
          <CameraPanel
            camera={camera}
            choose={() => upload.current.click()}
            useFile={useFile}
          />
        ) : (
          <>
            {screen === "upload" && (
              <section className="upload-screen">
                <div className="hero-copy">
                  <h1>
                    Nhận diện bệnh
                    <br />
                    trên lá cà chua
                  </h1>
                  <p className="intro">
                    Chọn ảnh một lá cà chua để xem gợi ý từ AI và cách chăm sóc
                    phù hợp.
                  </p>
                </div>
                <div className="art">
                  <LeafIllustration />
                </div>
                <div className="actions">
                  <button
                    className="button primary"
                    onClick={() => upload.current.click()}
                  >
                    <ImageIcon />
                    Tải ảnh lên
                  </button>
                  <button className="button secondary" onClick={capture}>
                    <Camera />
                    Chụp ảnh
                  </button>
                  {error && <p role="alert">{error}</p>}
                  <div className="support-card">
                    <ShieldCheck />
                    <div>
                      <p>JPG hoặc PNG · Tối đa 10 MiB, 20 MP</p>
                      <small>Ảnh chỉ được lưu khi bạn xác nhận.</small>
                    </div>
                  </div>
                </div>
                <LeafIllustration decorative />
              </section>
            )}
            {screen === "preview" && (
              <section className="split preview">
                <Frame
                  key={photo}
                  src={photo || undefined}
                  job={job}
                  onError={() => {
                    if (photo) {
                      go("upload", plant);
                      setError("Không đọc được ảnh. Hãy chọn lại.");
                    }
                  }}
                  onLoad={(e) => {
                    if (
                      e.target.naturalWidth * e.target.naturalHeight >
                      20000000
                    ) {
                      go("upload", plant);
                      setError("Ảnh vượt 20 MP. Chọn ảnh nhỏ hơn.");
                    } else ready(true);
                  }}
                />
                <div className="stack">
                  {job.phase ? (
                    <Progress job={job} />
                  ) : (
                    <>
                      <h1>Xem trước ảnh</h1>
                      <div className="quality-card">
                        <h2>Kiểm tra trước khi phân tích</h2>
                        <ul>
                          {[
                            "Chỉ một lá cà chua trong khung hình",
                            "Bề mặt lá rõ nét, không bị che",
                            "Ánh sáng đều, không bị chói",
                          ].map((t) => (
                            <li key={t}>{t}</li>
                          ))}
                        </ul>
                      </div>
                      <button
                        className="button primary"
                        disabled={!valid}
                        onClick={analyze}
                      >
                        Phân tích ảnh <ArrowRight size={19} />
                      </button>
                    </>
                  )}
                  <button
                    className="button secondary"
                    onClick={() => upload.current.click()}
                  >
                    Chọn ảnh khác
                  </button>
                  <button className="link" onClick={capture}>
                    Chụp lại
                  </button>
                </div>
              </section>
            )}
            {screen === "result" && (
              <Result
                data={result}
                photo={photo}
                review={() => setScreen("review")}
                reset={() => upload.current.click()}
                capture={capture}
              />
            )}
            {screen === "fallback" && (
              <section className="panel narrow stack">
                <h1>Chưa thể phân tích</h1>
                <p role="alert">{error}</p>
                <p>
                  Bạn có thể tự ghi nhận tình trạng lá nếu dịch vụ lưu vẫn hoạt
                  động. Bản ghi tay không có điểm AI.
                </p>
                <button className="button primary" onClick={analyze}>
                  <RefreshCw />
                  Thử lại
                </button>
                <button
                  className="button secondary"
                  onClick={() => setScreen("review")}
                >
                  Ghi tay
                </button>
                <button className="link" onClick={() => go("upload")}>
                  Hủy
                </button>
              </section>
            )}
            {screen === "review" && (
              <Review
                ai={result}
                photo={photo}
                plant={plant}
                cancel={() => setScreen(result ? "result" : "fallback")}
                submit={async (values) => {
                  const f = new FormData();
                  f.set("file", file);
                  f.set("confirmed", "true");
                  if (result) {
                    if (!result.ticket)
                      throw Error("Thiếu mã đối chiếu. Hãy phân tích lại.");
                    f.set("ticket", result.ticket);
                  }
                  Object.entries(values).forEach(([k, v]) => {
                    if (v) f.set(k, v);
                  });
                  await api("/predictions", "POST", f);
                  go("history", values.plant_id);
                }}
              />
            )}
            {["history", "plants"].includes(screen) && (
              <Garden key={revision} screen={screen} plant={plant} go={go} />
            )}
            {screen === "library" && <Library />}
          </>
        )}{" "}
      </main>
    </div>
  );
}
