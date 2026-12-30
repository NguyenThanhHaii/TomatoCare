import { defineConfig } from "@playwright/test";
const baseURL = process.env.TC_TEST_URL || "http://127.0.0.1:8013";
if (
  new URL(baseURL).hostname !== "127.0.0.1" ||
  new URL(baseURL).port === "8012"
)
  throw Error("Local integration only");
export default defineConfig({
  testDir: "./tests",
  workers: 1,
  use: { baseURL, browserName: "chromium", serviceWorkers: "block" },
});
