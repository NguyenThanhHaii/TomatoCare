import { useRef, useEffect, useState } from "react";

function stop(stream) {
  stream?.getTracks().forEach((track) => track.stop());
}

export function useCamera() {
  const session = useRef(null);
  const [view, set] = useState(null);
  function dispose() {
    const s = session.current;
    session.current = null;
    if (s) {
      stop(s.stream);
      if (s.url) URL.revokeObjectURL(s.url);
    }
  }
  function close() {
    dispose();
    set(null);
  }
  useEffect(() => dispose, []);
  async function open() {
    dispose();
    const s = {};
    session.current = s;
    set({ waiting: true });
    if (!window.isSecureContext) {
      set({ error: "Camera cần HTTPS hoặc localhost." });
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      set({ error: "Trình duyệt không hỗ trợ camera." });
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" } },
        audio: false,
      });
      if (session.current !== s) {
        stop(stream);
        return;
      }
      s.stream = stream;
      set({ stream });
    } catch (e) {
      if (session.current !== s) return;
      set({
        error:
          {
            NotAllowedError:
              "Quyền camera bị từ chối. Hãy kiểm tra cài đặt trình duyệt.",
            NotFoundError: "Không tìm thấy camera.",
            NotReadableError: "Camera đang bận hoặc bị khóa.",
            OverconstrainedError: "Camera không hỗ trợ chế độ này.",
          }[e.name] || "Không thể mở camera. Hãy kiểm tra thiết bị.",
      });
    }
  }
  function take(video) {
    const s = session.current;
    if (!s?.stream || video.readyState < 2 || !video.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    try {
      if (canvas.width * canvas.height > 2e7) {
        set({ error: "Ảnh vượt 20 MP." });
        return;
      }
      canvas.getContext("2d").drawImage(video, 0, 0);
      set({ waiting: true });
      canvas.toBlob(
        (blob) => {
          if (session.current !== s) return;
          if (!blob || blob.size > 10485760) {
            set({ error: "Không thể tạo ảnh dưới 10 MiB." });
            return;
          }
          const file = new File([blob], "camera.jpg", { type: "image/jpeg" });
          s.url = URL.createObjectURL(file);
          set({ file, url: s.url });
        },
        "image/jpeg",
        0.94,
      );
    } catch {
      set({ error: "Không thể chụp ảnh. Hãy thử lại." });
    } finally {
      stop(s.stream);
      s.stream = null;
    }
  }
  return { view, open, take, close };
}

export function CameraPanel({ camera, choose, useFile }) {
  const video = useRef(),
    [ready, setReady] = useState(false);
  const { view, close } = camera;
  useEffect(() => {
    setReady(false);
    if (view.stream && video.current) video.current.srcObject = view.stream;
  }, [view.stream]);
  return (
    <section className="panel narrow stack">
      <h1>Chụp ảnh lá</h1>
      {view.waiting && <p role="status">Đang chờ camera…</p>}
      {view.error && <p role="alert">{view.error}</p>}
      {view.stream && (
        <>
          <video
            ref={video}
            muted
            playsInline
            autoPlay
            onLoadedData={() => setReady(true)}
            onCanPlay={() => setReady(true)}
            className="preview-image"
          />
          <button
            className="button primary"
            disabled={!ready}
            onClick={() => camera.take(video.current)}
          >
            Chụp
          </button>
        </>
      )}
      {view.file && (
        <>
          <img className="preview-image" src={view.url} alt="Ảnh vừa chụp" />
          <button className="button primary" onClick={() => useFile(view.file)}>
            Dùng ảnh
          </button>
        </>
      )}
      {(view.file || view.error) && (
        <button className="button secondary" onClick={camera.open}>
          Chụp lại
        </button>
      )}
      <button
        className="link"
        onClick={() => {
          close();
          choose();
        }}
      >
        Tải ảnh lên
      </button>
      <button className="link" onClick={close}>
        Hủy
      </button>
    </section>
  );
}
