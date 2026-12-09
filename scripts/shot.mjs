// Capture d'un élément d'une page locale : node scripts/shot.mjs page.html out.png [sélecteur]
import { createRequire } from "module";
const require = createRequire(import.meta.url);
let pw;
try { pw = require("playwright"); } catch { pw = require(process.env.PW_PATH || "/opt/node-tools/node_modules/playwright"); }
const [, , page, out, sel] = process.argv;
const browser = await pw.chromium.launch();
const p = await browser.newPage({ deviceScaleFactor: 2 });
await p.goto("file://" + page);
const el = sel ? await p.$(sel) : null;
await (el || p).screenshot({ path: out, fullPage: !el });
await browser.close();
