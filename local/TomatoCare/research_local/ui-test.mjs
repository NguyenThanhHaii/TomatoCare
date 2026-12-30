import { chromium } from "../frontend/node_modules/playwright/index.mjs";
import assert from "node:assert/strict";
import path from "node:path";
const url = "http://127.0.0.1:8014",
  partial = process.argv.includes("--partial");
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (err) => errors.push(err.message));
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(msg.text().slice(0, 90));
  });
  await page.route("**/*", (r) => {
    if (
      !r
        .request()
        .url()
        .startsWith(url + "/")
    ) {
      errors.push("outside");
      return r.abort();
    }
    return r.continue();
  });
  page.setDefaultTimeout(12000);
  const button = (name) => page.getByRole("button", { name, exact: true });
  const shot = (name) =>
    page.screenshot({
      path: "../UI05_EVIDENCE/lab-" + name + ".png",
      mask: [page.locator("img")],
      maskColor: "#dae9df",
    });
  const fit = async () =>
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
  for (const [width, height] of partial
    ? [[1366, 768]]
    : [
        [1366, 768],
        [320, 640],
        [390, 844],
        [440, 956],
        [768, 1024],
        [1920, 1080],
      ]) {
    await page.setViewportSize({ width, height });
    await page.goto(url);
    await page.getByText("So sánh trên cùng một ảnh").waitFor();
    await page
      .locator("input")
      .setInputFiles("frontend/tests/fixtures/design-leaf.png");
    if ([1366, 390].includes(width)) {
      const start = Date.now();
      await button("Chạy 11 mô hình").click();
      await page
        .getByText(partial ? /10\/11 thành công/ : /11\/11 thành công/)
        .waitFor();
      const elapsed = Date.now() - start;
      assert(elapsed >= 2940);
      console.log("Live", width, elapsed, "ms");
      assert.equal(await page.locator("tbody tr").count(), 11);
      if (partial) await page.getByText(/Thiếu mô hình/).waitFor();
      await page.evaluate(() => window.scrollTo(0, 0));
      await shot(partial ? "partial" : width);
    }
    await fit();
    await button("Kết quả thực nghiệm").click();
    for (const [key, match] of [
      ["Dữ liệu", "0,06975"],
      ["So sánh mô hình", "98,43%"],
      ["Huấn luyện", "91,29%"],
      ["Ablation", "1,20"],
      ["Phân tích lỗi", "15 sai"],
    ]) {
      await button(key).click();
      await page.waitForFunction(
        (m) => document.body.innerText.includes(m),
        match,
      );
      const box = await button(key).boundingBox();
      assert(box.x >= -1 && box.x + box.width <= width + 1);
      if (key === "Huấn luyện" || key === "Phân tích lỗi") {
        const sel = page.getByLabel("Cấu hình", { exact: false }).first();
        await sel.selectOption("B08");
        if (key === "Huấn luyện")
          assert.equal(await page.locator("tbody tr").count(), 5);
        else await page.getByText(/6 sai/).waitFor();
        await sel.selectOption("M2");
        if (key === "Huấn luyện") {
          assert.equal(await page.locator(".plots svg").count(), 2);
          if (width === 1366 || width === 390) await shot("training-" + width);
        }
      }
      await fit();
      await page.keyboard.press("End");
      await fit();
    }
    console.log(width, "five tabs OK");
  }
  await page.goto(url + "/docs");
  await page.locator(".opblock").first().waitFor();
  assert.equal(await page.locator(".opblock").count(), 8);
  assert.deepEqual(errors, []);
  console.log("Offline Swagger 8 operations, no external requests");
} finally {
  await browser.close();
}
