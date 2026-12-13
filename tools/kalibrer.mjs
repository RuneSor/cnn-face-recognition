// Kjører tools/kalibrer.html i Chrome uten vindu og lagrer resultatet i tools/kalibrering.json.
//
//   mkdir -p /tmp/pw && (cd /tmp/pw && npm i playwright@1)
//   python3 -m http.server 8123            # fra prosjektmappen
//   PLAYWRIGHT_DIR=/tmp/pw node tools/kalibrer.mjs [http://localhost:8123]
import { createRequire } from "node:module";
import { writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const pwDir = process.env.PLAYWRIGHT_DIR;
const require = createRequire(pwDir ? path.resolve(pwDir) + "/" : import.meta.url);
let chromium;
try {
  ({ chromium } = require("playwright"));
} catch {
  console.error("Fant ikke Playwright. Sett PLAYWRIGHT_DIR til en mappe med playwright installert.");
  process.exit(1);
}

const base = process.argv[2] || "http://localhost:8123";
try {
  await fetch(base + "/tools/kalibrer.html");
} catch {
  console.error(`Får ikke kontakt med ${base}. Start python3 -m http.server 8123 i prosjektmappen.`);
  process.exit(1);
}

const browser = await chromium.launch({ channel: "chrome" });
const page = await browser.newPage();
page.on("console", msg => console.log(msg.text()));
await page.goto(base + "/tools/kalibrer.html");
await page.waitForFunction(() => window.result, null, { timeout: 30 * 60 * 1000, polling: 1000 });
const result = await page.evaluate(() => window.result);
await browser.close();
if (result.error) process.exit(1);

const here = path.dirname(fileURLToPath(import.meta.url));
writeFileSync(path.join(here, "kalibrering.json"), JSON.stringify(result));
console.log("Lagret tools/kalibrering.json");
