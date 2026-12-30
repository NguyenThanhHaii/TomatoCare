import { mkdirSync, copyFileSync } from "node:fs";
mkdirSync("dist/swagger", { recursive: true });
for (const name of [
  "swagger-ui-bundle.js",
  "swagger-ui.css",
  "LICENSE",
  "NOTICE",
  "swagger-ui-bundle.js.LICENSE.txt",
])
  copyFileSync("node_modules/swagger-ui-dist/" + name, "dist/swagger/" + name);
copyFileSync(
  "node_modules/@fontsource/be-vietnam-pro/LICENSE",
  "dist/font-license.txt",
);
