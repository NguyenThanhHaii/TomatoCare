import { CLASS_NAMES } from "./diseases";
export const MAX_FILE_BYTES = 10 * 1024 * 1024;
export const base =
  (import.meta.env.VITE_API_URL || "").trim().replace(/\/$/, "") + "/api/v1";
export function validateFile(file) {
  if (
    !file ||
    !["image/jpeg", "image/png"].includes(file.type) ||
    !/\.(jpe?g|png)$/i.test(file.name)
  )
    throw Error("Vui lòng chọn ảnh JPG hoặc PNG.");
  if (!file.size || file.size > MAX_FILE_BYTES)
    throw Error("Ảnh phải có dữ liệu và không vượt quá 10 MiB.");
}
export function validatePrediction(d) {
  const p = d?.probabilities,
    t = d?.threshold,
    c = d?.confidence;
  if (
    !p ||
    Object.keys(p).length !== 4 ||
    !CLASS_NAMES.every(
      (k) => Number.isFinite(p[k]) && p[k] >= 0 && p[k] <= 1,
    ) ||
    Math.abs(Object.values(p).reduce((a, b) => a + b, 0) - 1) > 1e-5 ||
    c !== Math.max(...Object.values(p)) ||
    p[d.predicted_class] !== c ||
    !(t === null || (Number.isFinite(t) && t >= 0 && t <= 1)) ||
    d.prediction_status !== (t !== null && c >= t ? "OK" : "UNCERTAIN") ||
    d.model?.name !== "UniRepLKNet-A" ||
    !d.model?.version?.trim() ||
    !Number.isFinite(d.inference_ms) ||
    d.inference_ms < 0
  )
    throw Error("Kết quả không hợp lệ. Hãy thử lại.");
  return d;
}
export async function api(path, method = "GET", body, signal) {
  const json = body && !(body instanceof FormData);
  let r;
  try {
    r = await fetch(base + path, {
      method,
      credentials: "include",
      cache: "no-store",
      signal: signal || AbortSignal.timeout(30000),
      headers: json ? { "Content-Type": "application/json" } : {},
      body: json ? JSON.stringify(body) : body,
    });
  } catch {
    throw Error("Không thể kết nối. Vui lòng thử lại.");
  }
  if (r.status === 204) return {};
  const b = await r.json().catch(() => null);
  if (!r.ok) {
    const fileError =
      [400, 413, 415, 422].includes(r.status) ||
      ["INVALID_IMAGE", "FILE_TOO_LARGE", "UNSUPPORTED_MEDIA_TYPE"].includes(
        b?.code,
      );
    const reason =
      r.status === 429
        ? "Dịch vụ đang bận."
        : r.status >= 500
          ? "Dịch vụ tạm thời không khả dụng."
          : (b?.code && b?.detail) || "Yêu cầu không thành công.";
    throw Object.assign(Error(reason), {
      status: r.status,
      fileError,
      code: b?.code,
    });
  }
  if (
    !b?.message ||
    !("data" in b) ||
    b.meta?.api_version !== "v1" ||
    !b.meta.timestamp?.endsWith("Z") ||
    !b.meta.request_id ||
    b.meta.request_id !== r.headers.get("X-Request-ID")
  )
    throw Error("Phản hồi không hợp lệ.");
  return { ...b, ticket: r.headers.get("X-Review-Token") };
}
export async function predict(file, signal) {
  const form = new FormData();
  form.append("file", file);
  const { data, ticket } = await api("/predict", "POST", form, signal);
  return { ...validatePrediction(data), ticket };
}
