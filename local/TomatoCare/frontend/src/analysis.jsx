import { useEffect, useRef, useState } from "react";
import "./analysis.css";

// A result may be revealed early. Only the visual effect has a minimum duration.
export function useAnalysis() {
  const current = useRef(null);
  const [phase, set] = useState("");
  function stop() {
    const job = current.current;
    current.current = null;
    if (job) {
      job.abort.abort();
      clearTimeout(job.timer);
      clearTimeout(job.timeout);
    }
  }
  function cancel() {
    stop();
    set("");
  }
  useEffect(() => stop, []);
  function reveal() {
    current.current?.reveal?.();
  }
  async function run(send, success, failure) {
    if (current.current) return;
    const job = {
      abort: new AbortController(),
      done: matchMedia("(prefers-reduced-motion: reduce)").matches,
    };
    current.current = job;
    set("waiting");
    if (!job.done)
      job.timer = setTimeout(() => {
        job.done = true;
        job.reveal?.();
      }, 3000);
    job.timeout = setTimeout(() => job.abort.abort(), 30000);
    try {
      const data = await send(job.abort.signal);
      if (current.current !== job) return;
      clearTimeout(job.timeout);
      job.reveal = () => {
        if (current.current === job) {
          cancel();
          success(data);
        }
      };
      if (job.done) job.reveal();
      else set("received");
    } catch (e) {
      if (current.current !== job) return;
      const timed = job.abort.signal.aborted;
      cancel();
      failure(timed ? Error("Quá thời gian chờ phân tích.") : e);
    }
  }
  return { phase, cancel, run, reveal };
}
export function Progress({ job }) {
  return (
    <div className="stack">
      <h2 role="status">
        {job.phase === "received" ? "Đã có kết quả" : "Đang phân tích ảnh"}
      </h2>
      {job.phase === "received" && (
        <button className="button primary" onClick={job.reveal}>
          Xem ngay
        </button>
      )}
      <button className="link" onClick={job.cancel}>
        Hủy phân tích
      </button>
    </div>
  );
}
export function Frame({ src, job, onLoad, onError }) {
  return (
    <div className={"photo-frame " + (job.phase ? "scanning" : "")}>
      <img
        className="preview-image"
        src={src}
        alt="Ảnh đã chọn"
        onLoad={onLoad}
        onError={onError}
      />
    </div>
  );
}
