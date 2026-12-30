// Real M2 integration. Only service outages, timeouts and invalid files are injected.
import { test, expect } from "@playwright/test";
import { fileURLToPath } from "node:url";
const leaf = fileURLToPath(
  new URL("./fixtures/design-leaf.png", import.meta.url),
);
async function choose(page) {
  await page.goto("/");
  await page.locator("input[type=file]").first().setInputFiles(leaf);
  await expect(
    page.getByRole("heading", { name: "Xem trước ảnh" }),
  ).toBeVisible();
}
const button = (page, name) => page.getByRole("button", { name, exact: true });
async function analyze(page) {
  await button(page, "Phân tích ảnh").click();
}
async function fit(page) {
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
}
for (const width of [320, 390, 768, 1024, 1440]) {
  test("layout and cancel " + width, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 });
    await page.addInitScript(() =>
      Object.defineProperty(navigator, "onLine", { value: false }),
    );
    await choose(page);
    await fit(page);
    await analyze(page);
    await expect(button(page, "Kiểm tra và lưu")).toBeVisible();
    await fit(page);
    await button(page, "Kiểm tra và lưu").click();
    await button(page, "Chưa xác định").click();
    await fit(page);
    await button(page, "Hủy").click();
    await button(page, "Lịch sử").click();
    await expect(page.getByText("Chưa có lần kiểm tra nào")).toBeVisible();
    await expect(page.locator("nav button")).toHaveCount(4);
  });
}
test("HTTP fixture 503 HTML, retry, manual save and delete", async ({
  page,
}) => {
  await page.route("**/api/v1/predict", (route) =>
    route.fulfill({
      status: 503,
      contentType: "text/html",
      body: "Unavailable",
    }),
  );
  await choose(page);
  await analyze(page);
  await expect(button(page, "Thử lại")).toBeVisible();
  await button(page, "Ghi tay").click();
  await button(page, "Xác nhận lưu").click();
  await expect(page.getByText("Ghi tay", { exact: true })).toBeVisible();
  page.once("dialog", (d) => d.accept());
  await button(page, "Xóa").click();
  await expect(page.getByText("Chưa có lần kiểm tra nào")).toBeVisible();
});
test("transport timeout fixture", async ({ page }) => {
  await page.clock.install();
  await page.route("**/api/v1/predict", () => {});
  await choose(page);
  await analyze(page);
  await expect(page.getByText("Đang phân tích ảnh")).toBeVisible();
  await page.clock.fastForward(30001);
  await expect(button(page, "Ghi tay")).toBeVisible();
  await expect(page.getByRole("alert")).toContainText("Quá thời gian");
});
test("invalid file requires replacement", async ({ page }) => {
  await page.goto("/");
  await page
    .locator("input[type=file]")
    .first()
    .setInputFiles({
      name: "bad.gif",
      mimeType: "image/gif",
      buffer: Buffer.from("bad"),
    });
  await expect(page.getByRole("alert")).toContainText("JPG");
  await expect(button(page, "Ghi tay")).toHaveCount(0);
});
test("plant, review, feedback, orphan history and deletion", async ({
  page,
}) => {
  await page.goto("/");
  await button(page, "Cây của tôi").click();
  await button(page, "Thêm cây").click();
  await page.getByLabel("Tên cây").fill("Cây thử");
  await button(page, "Lưu cây").click();
  await button(page, "Kiểm tra lá").click();
  await page.locator("input[type=file]").first().setInputFiles(leaf);
  await analyze(page);
  await button(page, "Kiểm tra và lưu").click();
  await button(page, "Chọn nhãn khác").click();
  await page.getByLabel("Tình trạng lá").selectOption({ index: 1 });
  await button(page, "Xác nhận lưu").click();
  await button(page, "Xem chi tiết").click();
  await button(page, "Thêm phản hồi").click();
  await button(page, "Chưa xác định").click();
  await button(page, "Lưu phản hồi").click();
  await expect(
    page.getByRole("heading", { name: "Chưa xác định", level: 1 }),
  ).toBeVisible();
  await button(page, "Cây của tôi").click();
  page.on("dialog", (d) => d.accept());
  await button(page, "Xóa").click();
  await expect(page.getByText("Bạn chưa thêm cây nào")).toBeVisible();
  await button(page, "Lịch sử").click();
  await expect(button(page, "Xem chi tiết")).toBeVisible();
  await button(page, "Xóa").click();
  await expect(page.getByText("Chưa có lần kiểm tra nào")).toBeVisible();
});
