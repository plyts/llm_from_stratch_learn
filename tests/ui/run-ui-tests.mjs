// Tests de l'interface HTML, navigateur sans tête (Playwright).
//   node run-ui-tests.mjs              -> tests seuls (CI)
//   node run-ui-tests.mjs --captures   -> tests + captures CAP-UI (clair/sombre, bureau/mobile)
// Écrit le rapport de contraste mesuré dans captures/raw/CAP-TEST-UI-CONTRAST.txt (si --captures).
import { chromium, devices } from "playwright";
import { readFileSync, writeFileSync, readdirSync, existsSync, mkdirSync, mkdtempSync, copyFileSync } from "node:fs";
import os from "node:os";
import { fileURLToPath } from "node:url";
import path from "node:path";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..", "..");
// GUIDES_DIR=build/ui/guides : inclut les guides des blocs scellés (préparés par scripts/ui_prepare.py)
const GUIDES = process.env.GUIDES_DIR ? path.resolve(ROOT, process.env.GUIDES_DIR) : path.join(ROOT, "guides");
const CAPTURES = process.argv.includes("--captures");
const fixture = JSON.parse(readFileSync(path.join(HERE, "fixture.json"), "utf8"));
const url = (p) => "file://" + path.join(GUIDES, p);
const PAGES = readdirSync(GUIDES).filter((f) => f.endsWith(".html")).sort((a, b) => (a === "index.html" ? -1 : b === "index.html" ? 1 : a.localeCompare(b)));
console.log("pages testées :", PAGES.join(", "));
const MODULE_PAGES = PAGES.filter((p) => p !== "index.html");

let failures = 0, passes = 0;
const results = [];
async function test(name, fn) {
  try { await fn(); passes++; results.push(`PASS  ${name}`); console.log(`PASS  ${name}`); }
  catch (e) { failures++; results.push(`ERROR ${name} :: ${e.message}`); console.log(`ERROR ${name}\n      ${e.message}`); }
}
function assert(cond, msg) { if (!cond) throw new Error(msg); }

const browser = await chromium.launch();

async function newPage(opts = {}) {
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 }, ...opts });
  const page = await ctx.newPage();
  page._errors = [];
  page.on("pageerror", (e) => page._errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") page._errors.push(m.text()); });
  return { ctx, page };
}

/* ------------------------------------------------------------------ tests */
await test("les pages se chargent sans erreur JS ni image cassée", async () => {
  for (const p of PAGES) {
    const { ctx, page } = await newPage();
    await page.goto(url(p));
    await page.waitForLoadState("load");
    await page.$$eval("img[src]", (imgs) => Promise.all(imgs.map((i) => { i.loading = "eager"; return i.decode().catch(() => {}); })));
    const broken = await page.$$eval("img[src]", (imgs) => imgs.filter((i) => !(i.complete && i.naturalWidth > 0)).map((i) => i.getAttribute("src")));
    assert(broken.length === 0, `${p}: images cassées ${broken.join(", ")}`);
    assert(page._errors.length === 0, `${p}: erreurs ${page._errors.join(" | ")}`);
    await ctx.close();
  }
});

// Page autonome : styles et JS actifs même hors du dossier guides/ (page téléchargée seule,
// visualiseur de fichiers) et dans l'aperçu blob: d'un bloc déchiffré (localStorage interdit).
async function styledAndAlive(page, label) {
  const font = await page.evaluate(() => getComputedStyle(document.body).fontFamily);
  assert(!/times/i.test(font) && /system-ui|segoe|roboto|sans/i.test(font), `${label}: CSS non appliqué (police ${font})`);
  const before = await page.getAttribute("html", "data-theme");
  await page.click("#theme-toggle");
  const after = await page.getAttribute("html", "data-theme");
  assert(before !== after, `${label}: JS inactif (le bouton de thème ne fait rien)`);
  const errs = page._errors.filter((e) => !/local resource|ERR_FILE_NOT_FOUND|Failed to load resource/.test(e));
  assert(errs.length === 0, `${label}: erreurs ${errs.join(" | ")}`);
  await imagesShown(page, label);
}
// Chaque capture s'affiche (octets intégrés en URL data:, pas de chemin relatif qui casse).
async function imagesShown(page, label) {
  await page.$$eval("img[src]", (imgs) => Promise.all(imgs.map((i) => { i.loading = "eager"; return i.decode().catch(() => {}); })));
  const r = await page.$$eval("img[src]", (imgs) => ({
    broken: imgs.filter((i) => !(i.complete && i.naturalWidth > 0)).map((i) => (i.getAttribute("src") || "").slice(0, 50)),
    relative: imgs.filter((i) => !i.getAttribute("src").startsWith("data:")).map((i) => i.getAttribute("src")),
  }));
  assert(r.broken.length === 0, `${label}: images cassées ${r.broken.join(", ")}`);
  assert(r.relative.length === 0, `${label}: images non intégrées ${r.relative.join(", ")}`);
}
await test("page autonome : styles, JS et images actifs hors de guides/ et en aperçu blob", async () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "guide-seul-"));
  for (const p of PAGES) {
    copyFileSync(path.join(GUIDES, p), path.join(tmp, p));
    const { ctx, page } = await newPage();
    await page.goto("file://" + path.join(tmp, p));
    await styledAndAlive(page, `${p} seule`);
    await ctx.close();
  }
  for (const p of MODULE_PAGES) {
    const { ctx, page } = await newPage();
    await page.goto(url("index.html"));
    const html = readFileSync(path.join(GUIDES, p), "utf8").replace("<head>", '<head><base href="' + url("") + '">');
    const blobUrl = await page.evaluate((h) => URL.createObjectURL(new Blob([h], { type: "text/html" })), html);
    page._errors = [];
    await page.goto(blobUrl);
    await styledAndAlive(page, `${p} en aperçu blob`);
    await ctx.close();
  }
});

// Sommaire d'un guide de module : chaque lien une seule fois, chacun mène à un élément de la page
// (ERR-0043 : un guide listait les sections 1 à 7 une seconde fois sous « 4. Implémentation »).
await test("sommaire des guides : liens uniques, chacun vers une section de la page", async () => {
  for (const p of MODULE_PAGES) {
    const { ctx, page } = await newPage();
    await page.goto(url(p));
    const r = await page.$$eval("nav.toc a[href^='#']", (as) => {
      const hrefs = as.map((a) => a.getAttribute("href"));
      return {
        n: hrefs.length,
        doublons: [...new Set(hrefs.filter((h, i) => hrefs.indexOf(h) !== i))],
        orphelins: hrefs.filter((h) => !document.getElementById(decodeURIComponent(h.slice(1)))),
      };
    });
    assert(r.n > 0, `${p}: sommaire vide`);
    assert(r.doublons.length === 0, `${p}: liens en double dans le sommaire ${r.doublons.join(", ")}`);
    assert(r.orphelins.length === 0, `${p}: liens du sommaire sans cible ${r.orphelins.join(", ")}`);
    await ctx.close();
  }
});

await test("tableau de bord : I-1 en cours, I-2 verrouillé avec champ de clé, 6 scénarios", async () => {
  const { ctx, page } = await newPage();
  await page.goto(url("index.html"));
  assert((await page.$$(".scenario")).length === 6, "6 cartes de scénario attendues");
  const s1 = await page.textContent('li[data-module="I-1"] .state');
  assert(s1.includes("en cours"), "I-1 doit être en cours : " + s1);
  const s2 = await page.textContent('li[data-module="I-2"] .state');
  assert(s2.includes("verrouillé"), "I-2 doit être verrouillé");
  assert(await page.$('li[data-module="I-2"] form.keyform input'), "champ « Entrer la clé » absent");
  assert(!(await page.$('li[data-module="S1-1"] a')), "S1-1 ne doit pas être cliquable");
  await ctx.close();
});

await test("bascule de thème + mémorisation après rechargement", async () => {
  const { ctx, page } = await newPage();
  await page.goto(url("index.html"));
  const before = await page.getAttribute("html", "data-theme");
  await page.click("#theme-toggle");
  const after = await page.getAttribute("html", "data-theme");
  assert(before !== after, "le thème ne change pas");
  await page.goto(url("I-1.html"));
  assert((await page.getAttribute("html", "data-theme")) === after, "thème non mémorisé entre pages");
  await ctx.close();
});

await test("boutons Copier (code) et NotebookLM", async () => {
  const { ctx, page } = await newPage();
  await ctx.grantPermissions(["clipboard-read", "clipboard-write"]).catch(() => {});
  for (const mp of MODULE_PAGES) {
  await page.goto(url(mp));
  const n = await page.$$eval(".code", (els) => els.length);
  const btns = await page.$$eval(".code .copy", (els) => els.length);
  assert(n > 0 && n === btns, `chaque bloc de code doit avoir un bouton (${btns}/${n})`);
  async function clickAndCopied(sel) {
    await page.evaluate(() => { window.__lastCopied = null; });
    await page.click(sel);
    await page.waitForFunction(() => window.__lastCopied !== null, null, { timeout: 5000 });
    return page.evaluate(() => window.__lastCopied);
  }
  const copied = await clickAndCopied(".code .copy");
  const expected = await page.$eval(".code pre", (e) => e.innerText);
  assert(copied === expected, "le texte copié diffère du bloc de code");
  for (const [label, id] of [["Copier le pack", "nlm-pack"], ["Copier prompt quiz", "nlm-quiz"], ["Copier prompt carte mentale", "nlm-mindmap"], ["Copier prompt audio", "nlm-audio"]]) {
    const c = await clickAndCopied(`button:has-text("${label}")`);
    const v = await page.$eval("#" + id, (e) => e.value);
    assert(v.length > 50 && c === v, `${mp} ${label} : contenu copié incorrect`);
  }
  const href = await page.getAttribute('a:has-text("Ouvrir NotebookLM")', "href");
  assert(href === "https://notebooklm.google.com", "lien NotebookLM");
  }
  await ctx.close();
});

await test("mauvaise clé refusée, essais comptés", async () => {
  const { ctx, page } = await newPage();
  await page.goto(url("index.html"));
  await page.fill('li[data-module="I-2"] input', "ma-mau-vai-se-cle");
  await page.click('li[data-module="I-2"] button');
  await page.waitForSelector('li[data-module="I-2"] .out .status.error', { timeout: 15000 });
  const p = await page.evaluate(() => JSON.parse(localStorage.getItem("llmfs-progress-v1")));
  assert(p.cles["I-2"].essais === 1 && !p.cles["I-2"].ouvert_le, "compteur d'essais");
  await ctx.close();
});

await test("blocs chiffrés chargés à la demande, un fichier par bloc (assets/locked/)", async () => {
  const { ctx, page } = await newPage();
  const asked = [];
  page.on("request", (r) => { if (r.url().includes("/assets/locked")) asked.push(r.url()); });
  await page.goto(url("index.html"));
  const before = await page.evaluate(() => ({ loaded: window.LOCKED_BLOCKS, sealed: window.SEALED_BLOCKS }));
  assert(before.loaded === undefined && asked.length === 0, "aucun bloc chiffré chargé à l'ouverture : " + asked.join(", "));
  assert(Array.isArray(before.sealed) && before.sealed.includes("I-2"), "liste des blocs scellés absente");
  const res = await page.evaluate(async () => {
    const b = await window.__porte.loadSealed("I-2");
    const none = await window.__porte.loadSealed("bloc-inexistant");
    return { bloc: b && b.bloc, archive: !!(b && b.archive), others: Object.keys(window.LOCKED_BLOCKS), none };
  });
  assert(res.bloc === "I-2" && res.archive === true, "I-2 chargé depuis assets/locked/I-2.js : " + JSON.stringify(res));
  assert(res.others.length === 1, "seul le bloc demandé est chargé : " + res.others.join(", "));
  assert(res.none === null, "un bloc absent donne null, sans exception");
  assert(asked.length === 2 && asked[0].endsWith("/assets/locked/I-2.js"), "requêtes : " + asked.join(", "));
  await ctx.close();
});

await test("WebCrypto ouvre un bloc scellé par Python (porte factice, clé connue)", async () => {
  const { ctx, page } = await newPage();
  await page.goto(url("index.html"));
  const res = await page.evaluate(async (fx) => {
    window.GATES = fx.gates; window.LOCKED_BLOCKS = fx.blocks;
    const out = document.createElement("div"); document.body.appendChild(out);
    const ok = await window.__porte.tryKey("I-2", " KA LO-test ", out);
    out.id = "sortie-test";
    return { ok, text: out.textContent, link: out.querySelector("a") && out.querySelector("a").textContent };
  }, fixture);
  assert(res.ok, "la clé factice devrait ouvrir le bloc : " + res.text);
  assert(res.text.includes("3 fichier(s)"), "le tar doit contenir 3 fichiers : " + res.text);
  assert(res.link === "Ouvrir guides/I-2.html", "lien vers le guide déchiffré");
  // l'aperçu s'ouvre dans un nouvel onglet, depuis file:// : la capture du bloc doit s'y afficher
  const [preview] = await Promise.all([ctx.waitForEvent("page"), page.click("#sortie-test a")]);
  await preview.waitForLoadState("load");
  await imagesShown(preview, "aperçu du bloc factice");
  const cap = await preview.getAttribute("img", "data-capture");
  assert(cap === "captures/CAP-TEST-FIXTURE.png", "chemin d'origine gardé : " + cap);
  await preview.close();
  const bad = await page.evaluate(async () => {
    const out = document.createElement("div");
    return window.__porte.tryKey("I-2", "ka-lo-faux", out);
  });
  assert(bad === false, "une mauvaise clé ne doit rien ouvrir");
  await ctx.close();
});

// Ajouté avec le portail React : avant lui, le tableau de bord était reconstruit juste après une
// bonne clé, et le lien d'aperçu du bloc déchiffré disparaissait aussitôt affiché.
await test("clé correcte saisie dans le tableau de bord : le lien d'aperçu reste affiché", async () => {
  const { ctx, page } = await newPage();
  await page.goto(url("index.html"));
  await page.evaluate((fx) => { window.GATES = fx.gates; window.LOCKED_BLOCKS = fx.blocks; }, fixture);
  await page.fill('li[data-module="I-2"] form.keyform input', " KA LO-test ");
  await page.click('li[data-module="I-2"] form.keyform button');
  const link = 'li[data-module="I-2"] a:has-text("Ouvrir guides/I-2.html")';
  await page.waitForSelector(link, { timeout: 15000 });
  const st = await page.textContent('li[data-module="I-2"] .state');
  assert(st.includes("en cours"), "I-2 doit passer « en cours » : " + st);
  assert(await page.$('li[data-module="I-2"] .status.pass'), "statut PASS affiché");
  assert(!(await page.$('li[data-module="I-2"] form.keyform')), "le champ de clé disparaît une fois le bloc ouvert");
  await page.waitForTimeout(300);
  assert(await page.$(link), "le lien d'aperçu doit rester affiché");
  await ctx.close();
});

await test("tableau de bord : saisie -> validé, export JSON, import JSON", async () => {
  const { ctx, page } = await newPage();
  await page.goto(url("index.html"));
  const row = 'tr[data-module="I-1"]';
  await page.fill(`${row} input[data-f="debut"]`, "2026-12-09"); await page.dispatchEvent(`${row} input[data-f="debut"]`, "change");
  for (const [f, v] of [["page_blanche_min", "42"], ["anki_j1", "95"], ["explication", "17"]]) {
    await page.fill(`${row} input[data-f="${f}"]`, v); await page.dispatchEvent(`${row} input[data-f="${f}"]`, "change");
  }
  await page.check(`${row} input[data-f="recitation"]`);
  const st = await page.textContent('li[data-module="I-1"] .state');
  assert(st.includes("validé"), "I-1 devrait être validé : " + st);
  const rev = await page.textContent(`${row} td:nth-child(10)`);
  assert(rev.includes("2026-12-10") && rev.includes("2026-12-16") && rev.includes("2027-01-08"), "dates de révision J+1/J+7/J+30 : " + rev);
  const [dl] = await Promise.all([page.waitForEvent("download"), page.click("#export-json")]);
  assert(dl.suggestedFilename() === "progress.json", "nom du fichier exporté");
  const exported = JSON.parse(await page.evaluate(() => window.__lastExport));
  assert(exported.modules["I-1"].page_blanche_min === 42, "export incomplet");
  await page.evaluate(() => localStorage.clear());
  await page.reload();
  assert((await page.textContent('li[data-module="I-1"] .state')).includes("en cours"), "après effacement : en cours");
  await page.setInputFiles("#import-json", { name: "progress.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(exported)) });
  await page.waitForFunction(() => document.querySelector('li[data-module="I-1"] .state').textContent.includes("validé"));
  await ctx.close();
});

await test("indices gradués cachés par défaut, révélés un par un", async () => {
  const { ctx, page } = await newPage();
  await page.goto(url("I-1.html"));
  assert((await page.$$("#hints-i1 li:not([hidden])")).length === 0, "indices visibles par défaut");
  await page.click("summary:has-text('Indices gradués')");
  await page.click('[data-reveal="hints-i1"]');
  assert((await page.$$("#hints-i1 li:not([hidden])")).length === 1, "un seul indice après un clic");
  await ctx.close();
});

await test("zoom des captures au clic", async () => {
  const { ctx, page } = await newPage();
  await page.goto(url("I-1.html"));
  await page.click("figure.cap img >> nth=0");
  assert(await page.$(".zoom.open"), "zoom non ouvert");
  await page.keyboard.press("Escape");
  assert(!(await page.$(".zoom.open")), "zoom non refermé");
  await ctx.close();
});

await test("mobile : pas de défilement horizontal", async () => {
  const { ctx, page } = await newPage({ ...devices["iPhone 13"] });
  for (const p of PAGES) {
    await page.goto(url(p));
    const over = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    assert(over <= 1, `${p}: débordement horizontal de ${over}px`);
  }
  await ctx.close();
});

/* ------------------------------------------------------- contraste WCAG */
const contrastRows = [];
await test("contraste WCAG AA (texte ≥ 4,5:1 ; grand texte ≥ 3:1) dans les deux thèmes", async () => {
  const problems = [];
  for (const theme of ["light", "dark"]) {
    for (const p of PAGES) {
      const { ctx, page } = await newPage();
      await page.addInitScript((t) => localStorage.setItem("llmfs-theme", t), theme);
      await page.goto(url(p));
      await page.$$eval("details", (ds) => ds.forEach((d) => (d.open = true)));
      await page.$$eval("li[hidden]", (ls) => ls.forEach((l) => (l.hidden = false)));
      const r = await page.evaluate(() => {
        function parse(c) { const m = c.match(/[\d.]+/g); return m ? m.map(Number) : [0, 0, 0, 0]; }
        function lum([r, g, b]) { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b); }
        function blend(top, bot) { const a = top[3] ?? 1; return [0, 1, 2].map((i) => top[i] * a + bot[i] * (1 - a)); }
        function bgOf(el) {
          const stack = [];
          for (let e = el; e; e = e.parentElement) { const c = parse(getComputedStyle(e).backgroundColor); if ((c[3] ?? 1) > 0) stack.push(c); if ((c[3] ?? 1) >= 1) break; }
          let bg = [255, 255, 255]; if (stack.length && (stack[stack.length - 1][3] ?? 1) >= 1) bg = stack.pop().slice(0, 3);
          while (stack.length) bg = blend(stack.pop(), bg);
          return bg;
        }
        const rows = [];
        const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        const seen = new Set();
        while (walker.nextNode()) {
          const n = walker.currentNode; if (!n.textContent.trim()) continue;
          const el = n.parentElement; if (seen.has(el)) continue; seen.add(el);
          const cs = getComputedStyle(el); const rect = el.getBoundingClientRect();
          if (cs.visibility === "hidden" || cs.display === "none" || rect.width === 0 || el.closest(".zoom,#toast,script,style")) continue;
          if (rect.left < -500) continue; // liens d'évitement hors écran
          const fg = blend(parse(cs.color), bgOf(el)); const bg = bgOf(el);
          const L1 = lum(fg), L2 = lum(bg); const ratio = (Math.max(L1, L2) + 0.05) / (Math.min(L1, L2) + 0.05);
          const size = parseFloat(cs.fontSize); const bold = parseInt(cs.fontWeight) >= 700;
          const large = size >= 24 || (bold && size >= 18.66);
          rows.push({ tag: el.tagName.toLowerCase(), cls: el.className && String(el.className).slice(0, 30), text: n.textContent.trim().slice(0, 40), ratio: Math.round(ratio * 100) / 100, large });
        }
        return rows;
      });
      let min = Infinity, minRow = null;
      for (const row of r) {
        const need = row.large ? 3 : 4.5;
        if (row.ratio < min) { min = row.ratio; minRow = row; }
        if (row.ratio < need) problems.push(`${theme} ${p} <${row.tag} class="${row.cls}"> « ${row.text} » ${row.ratio}:1 < ${need}`);
      }
      contrastRows.push(`${theme.padEnd(5)} ${p.padEnd(11)} éléments texte=${String(r.length).padStart(4)}  ratio min=${min.toFixed(2)}:1  (« ${minRow && minRow.text} »)`);
      await ctx.close();
    }
  }
  assert(problems.length === 0, problems.slice(0, 8).join("\n      "));
});

/* ---------------------------------------------------------------- captures */
if (CAPTURES) {
  const shots = [];
  for (const p of PAGES) {
    for (const theme of ["light", "dark"]) {
      for (const [dev, opts] of [["bureau", { viewport: { width: 1280, height: 860 }, deviceScaleFactor: 2 }], ["mobile", { ...devices["iPhone 13"] }]]) {
        const { ctx, page } = await newPage(opts);
        await page.addInitScript((t) => localStorage.setItem("llmfs-theme", t), theme);
        await page.goto(url(p));
        const name = `CAP-UI-${p.replace(".html", "")}-${theme === "light" ? "clair" : "sombre"}-${dev}.png`;
        // Pages des blocs scellés : captures rangées à part (elles seront scellées avec le bloc).
        const sealed = !existsSync(path.join(ROOT, "guides", p));
        const dir = sealed ? path.join(ROOT, "build", "ui", "sealed-captures") : path.join(ROOT, "captures");
        mkdirSync(dir, { recursive: true });
        await page.screenshot({ path: path.join(dir, name), fullPage: false });
        shots.push(name);
        await ctx.close();
      }
    }
  }
  writeFileSync(path.join(ROOT, "captures", "raw", "CAP-UI-list.txt"), shots.join("\n") + "\n");
}

const summary = `\n${passes} PASS, ${failures} ERROR`;
console.log(summary);
console.log("\nContraste mesuré (ratio WCAG minimal par page et par thème) :");
for (const r of contrastRows) console.log("  " + r);
if (CAPTURES) {
  writeFileSync(path.join(ROOT, "captures", "raw", "CAP-TEST-UI-CONTRAST.txt"),
    "Ratios de contraste WCAG mesurés par tests/ui/run-ui-tests.mjs (Chromium sans tête)\n" + contrastRows.join("\n") + "\n");
}
await browser.close();
process.exit(failures ? 1 : 0);
