export async function request(path, init = {}) {
  const res = await fetch(path, {
    ...init,
    credentials: "omit",
    cache: "no-store",
  });
  const body = await res.json();
  if (!res.ok) throw Error(body.detail || "Không thể xử lý yêu cầu.");
  if (body.meta.request_id !== res.headers.get("X-Request-ID"))
    throw Error("Phản hồi không hợp lệ");
  return body.data;
}
