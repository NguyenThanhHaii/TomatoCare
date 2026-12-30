import { build } from "../frontend/node_modules/vite/dist/node/index.js";
import { fileURLToPath } from "node:url";
import { copyFileSync, mkdirSync } from "node:fs";
const here = fileURLToPath(new URL(".", import.meta.url)),
  dirs = here + "../frontend/node_modules/";
await build({
  root: here,
  configFile: false,
  envFile: false,
  publicDir: false,
  esbuild: { jsx: "automatic" },
  resolve: {
    alias: {
      "react-dom": dirs + "react-dom",
      react: dirs + "react",
      "@fontsource": dirs + "@fontsource",
    },
  },
  build: { outDir: "dist", emptyOutDir: true },
});
mkdirSync(here + "dist/swagger", { recursive: true });
for (const f of [
  "swagger-ui-bundle.js",
  "swagger-ui.css",
  "NOTICE",
  "LICENSE",
  "swagger-ui-bundle.js.LICENSE.txt",
])
  copyFileSync(dirs + "swagger-ui-dist/" + f, here + "dist/swagger/" + f);
copyFileSync(here + "../frontend/public/icon.svg", here + "dist/icon.svg");
copyFileSync(
  dirs + "@fontsource/be-vietnam-pro/LICENSE",
  here + "dist/font-license.txt",
);
