export const CLASS_NAMES = [
  "Healthy",
  "Early Blight",
  "Late Blight",
  "Leaf Mold",
];
export const title = (label) =>
  ["Lá khỏe", "Đốm vòng", "Sương mai", "Mốc lá"][CLASS_NAMES.indexOf(label)] ||
  "Chưa xác định";
export const percent = (n) =>
  (100 * n).toLocaleString("vi-VN", {
    minimumFractionDigits: 1,
    maximumFractionDigits: 2,
  }) + "%";
