/* Guide LLM from scratch — comportements communs (hors ligne, sans dépendance).
   - thème clair/sombre mémorisé ; boutons copier ; zoom des captures ;
   - tableau de bord (localStorage) avec export/import JSON ;
   - champ « Entrer la clé » : vérification PBKDF2 + déchiffrement AES-GCM (WebCrypto). */
(function () {
  "use strict";
  const THEME_KEY = "llmfs-theme";
  const PROGRESS_KEY = "llmfs-progress-v1";

  /* ---------------------------------------------------------------- thème */
  function applyTheme(t) {
    document.documentElement.setAttribute("data-theme", t);
    const b = document.getElementById("theme-toggle");
    if (b) {
      b.textContent = t === "dark" ? "☀ Thème clair" : "☾ Thème sombre";
      b.setAttribute("aria-pressed", String(t === "dark"));
    }
  }
  // Stockage tolérant : dans un aperçu blob: ou un visualiseur, localStorage peut être interdit.
  const store = {
    get(k) { try { return window.localStorage.getItem(k); } catch (e) { return null; } },
    set(k, v) { try { window.localStorage.setItem(k, v); return true; } catch (e) { return false; } },
  };
  const saved = store.get(THEME_KEY);
  const initial = saved || (window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  applyTheme(initial);

  function toast(msg) {
    let el = document.getElementById("toast");
    if (!el) {
      el = document.createElement("div");
      el.id = "toast"; el.className = "toast"; el.setAttribute("role", "status");
      document.body.appendChild(el);
    }
    el.textContent = msg; el.classList.add("show");
    clearTimeout(el._t); el._t = setTimeout(() => el.classList.remove("show"), 1600);
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
    } catch (e) {
      const ta = document.createElement("textarea");
      ta.value = text; document.body.appendChild(ta); ta.select();
      document.execCommand("copy"); ta.remove();
    }
    window.__lastCopied = text; // utilisé par les tests de l'interface
    toast("Copié ✔");
  }

  /* -------------------------------------------------------------- progrès */
  function loadProgress() {
    try { return JSON.parse(store.get(PROGRESS_KEY)) || { version: 1, modules: {}, cles: {}, secours: [] }; }
    catch (e) { return { version: 1, modules: {}, cles: {}, secours: [] }; }
  }
  function saveProgress(p) { store.set(PROGRESS_KEY, JSON.stringify(p, null, 1)); }
  function addDays(iso, n) { const d = new Date(iso + "T00:00:00Z"); d.setUTCDate(d.getUTCDate() + n); return d.toISOString().slice(0, 10); }
  function today() { return new Date().toISOString().slice(0, 10); }

  /* --------------------------------------------------------------- crypto */
  const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  function toB64(u8) { // par tranches : String.fromCharCode(...u8) dépasserait la pile
    let s = "";
    for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(s);
  }
  const IMAGE_MIME = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp", svg: "image/svg+xml" };
  async function deriveBits(secret, saltB64, iter) {
    const base = await crypto.subtle.importKey("raw", new TextEncoder().encode(secret), "PBKDF2", false, ["deriveBits"]);
    return new Uint8Array(await crypto.subtle.deriveBits({ name: "PBKDF2", hash: "SHA-256", salt: b64(saltB64), iterations: iter }, base, 256));
  }
  function normalizeKey(t) { return t.trim().toLowerCase().replace(/[_ ]/g, "-").split("-").filter(Boolean).join("-"); }
  async function keyMatches(key, rec) {
    const bits = await deriveBits(key, rec.salt, rec.iter);
    const ref = b64(rec.hash);
    if (bits.length !== ref.length) return false;
    let diff = 0; for (let i = 0; i < ref.length; i++) diff |= bits[i] ^ ref[i];
    return diff === 0;
  }
  async function unseal(blob, secret) {
    const raw = await deriveBits(secret, blob.salt, blob.iter);
    const key = await crypto.subtle.importKey("raw", raw, "AES-GCM", false, ["decrypt"]);
    const params = { name: "AES-GCM", iv: b64(blob.nonce) };
    if (blob.aad) params.additionalData = new TextEncoder().encode(blob.aad);
    return new Uint8Array(await crypto.subtle.decrypt(params, key, b64(blob.ct)));
  }
  async function gunzip(bytes) {
    const ds = new DecompressionStream("gzip");
    const buf = await new Response(new Blob([bytes]).stream().pipeThrough(ds)).arrayBuffer();
    return new Uint8Array(buf);
  }
  function untar(bytes) {
    const files = {}; let off = 0; const dec = new TextDecoder();
    let paxName = null;
    while (off + 512 <= bytes.length) {
      const h = bytes.subarray(off, off + 512);
      if (h.every((x) => x === 0)) break;
      let name = dec.decode(h.subarray(0, 100)).replace(/\0.*$/s, "");
      const prefix = dec.decode(h.subarray(345, 500)).replace(/\0.*$/s, "");
      if (prefix) name = prefix + "/" + name;
      const size = parseInt(dec.decode(h.subarray(124, 136)).replace(/\0.*$/s, "").trim() || "0", 8);
      const type = String.fromCharCode(h[156]);
      const data = bytes.subarray(off + 512, off + 512 + size);
      if (type === "x") {
        const m = dec.decode(data).match(/\d+ path=([^\n]*)\n/); paxName = m ? m[1] : null;
      } else if (type === "0" || type === "\0") {
        files[paxName || name] = data; paxName = null;
      }
      off += 512 + Math.ceil(size / 512) * 512;
    }
    return files;
  }

  // Un fichier par bloc chiffré (assets/locked/<bloc>.js), chargé à la demande par une balise
  // <script> : marche aussi en file://, où fetch est refusé. Déjà présent (tests) : réutilisé.
  function loadSealed(blockId) {
    const have = window.LOCKED_BLOCKS && window.LOCKED_BLOCKS[blockId];
    if (have) return Promise.resolve(have);
    return new Promise((resolve) => {
      const s = document.createElement("script");
      s.src = "assets/locked/" + encodeURIComponent(blockId) + ".js";
      s.onload = () => resolve((window.LOCKED_BLOCKS || {})[blockId] || null);
      s.onerror = () => { s.remove(); resolve(null); };
      document.head.appendChild(s);
    });
  }

  async function tryKey(blockId, keyText, out) {
    const gates = window.GATES || {};
    const gateId = Object.keys(gates).find((g) => gates[g].bloc_suivant === blockId);
    const p = loadProgress();
    const rec = (p.cles[blockId] = p.cles[blockId] || { essais: 0 });
    rec.essais += 1; saveProgress(p);
    if (!gateId) { out.textContent = "Aucune porte connue pour ce bloc."; return false; }
    const key = normalizeKey(keyText);
    out.textContent = "Vérification…";
    const ok = await keyMatches(key, gates[gateId].cle);
    if (!ok) { out.innerHTML = '<span class="status error">ERROR</span> Clé incorrecte (essai ' + rec.essais + ")."; return false; }
    rec.ouvert_le = today(); saveProgress(p);
    const known = (window.LOCKED_BLOCKS && window.LOCKED_BLOCKS[blockId]) || (window.SEALED_BLOCKS || []).includes(blockId);
    if (!known) {
      out.innerHTML = '<span class="status pass">PASS</span> Clé correcte. Ce bloc n\'est pas encore produit : il apparaîtra déverrouillé dès sa publication.';
      renderDashboard();
      return true;
    }
    out.textContent = "Chargement du bloc chiffré…";
    const sealed = await loadSealed(blockId);
    if (!sealed) {
      out.innerHTML = '<span class="status warn">WARN</span> Clé correcte, mais le bloc chiffré est introuvable : ouvre la page depuis le dossier <code>guides/</code> du dépôt (fichier <code>assets/locked/' + blockId + '.js</code>), ou lance <code>python porte.py open ' + blockId + " &lt;clé&gt;</code>.";
      renderDashboard();
      return true;
    }
    const files = untar(await gunzip(await unseal(sealed.archive, key)));
    const html = Object.keys(files).find((n) => n.startsWith("guides/") && n.endsWith(".html"));
    out.innerHTML = '<span class="status pass">PASS</span> Bloc déchiffré : ' + Object.keys(files).length +
      " fichier(s). Pour l'installer dans le dépôt : <code>python porte.py open " + blockId + " &lt;clé&gt;</code>. ";
    if (html) {
      // Aperçu dans le navigateur : <base> pour que assets/ et ../captures/ se résolvent.
      const base = location.href.replace(/[^/]*$/, "");
      let page = new TextDecoder().decode(files[html]).replace("<head>", '<head><base href="' + base + '">');
      // Images contenues dans le bloc : intégrées en URL data:, comme porte.py open le fait. Une
      // URL blob: ne marche pas ici : refusée depuis file:// (« Not allowed to load local
      // resource »), et révoquée dès que cette page-ci est quittée.
      page = page.replace(/src="\.\.\/(captures\/[^"]+)"/g, (m, rel) => {
        const mime = IMAGE_MIME[(rel.split(".").pop() || "").toLowerCase()];
        return files[rel] && mime ? 'src="data:' + mime + ";base64," + toB64(files[rel]) + '" data-capture="' + rel + '"' : m;
      });
      const url = URL.createObjectURL(new Blob([page], { type: "text/html" }));
      const a = document.createElement("a"); a.href = url; a.target = "_blank"; a.textContent = "Ouvrir " + html;
      out.appendChild(a);
    }
    renderDashboard();
    return true;
  }
  window.__porte = { tryKey, normalizeKey, loadSealed }; // exposé pour les tests de l'interface

  /* ------------------------------------------------------- tableau de bord */
  function moduleState(mod, p) {
    if (mod.id === "I-1" || (mod.ouvert_par && p.cles[mod.id] && p.cles[mod.id].ouvert_le)) {
      const m = p.modules[mod.id] || {};
      const valide = m.page_blanche_min > 0 && m.explication >= 16 && m.anki_j1 >= 90 && m.recitation === true;
      return valide ? "valide" : "en-cours";
    }
    return "verrouille";
  }
  const STATE_LABEL = { verrouille: "verrouillé", "en-cours": "en cours", valide: "validé" };

  function renderDashboard() {
    const root = document.getElementById("dashboard");
    if (!root || !window.PARCOURS) return;
    const p = loadProgress();
    root.innerHTML = "";
    for (const sc of window.PARCOURS) {
      const card = document.createElement("section");
      card.className = "scenario"; card.style.setProperty("--c", sc.couleur);
      card.setAttribute("aria-label", sc.titre);
      const scOpen = sc.modules.some((m) => moduleState(m, p) !== "verrouille");
      card.innerHTML = "<h3>" + sc.titre + ' <span class="state" data-state="' + (scOpen ? "en-cours" : "verrouille") + '">' +
        (scOpen ? "ouvert" : "verrouillé") + "</span></h3>";
      const ul = document.createElement("ul");
      for (const mod of sc.modules) {
        const st = moduleState(mod, p);
        const li = document.createElement("li");
        li.dataset.module = mod.id;
        const title = mod.fichier && st !== "verrouille" ? '<a href="' + mod.fichier + '">' + mod.id + " " + mod.titre + "</a>" : mod.id + " " + mod.titre;
        li.innerHTML = title + ' <span class="state" data-state="' + st + '">' + STATE_LABEL[st] + "</span>" +
          (mod.produit ? "" : ' <span class="muted">(pas encore produit)</span>');
        if (st === "verrouille" && mod.ouvert_par) {
          const f = document.createElement("form");
          f.className = "keyform";
          f.innerHTML = '<label class="muted" for="k-' + mod.id + '">Clé de ' + mod.ouvert_par + "</label>" +
            '<input id="k-' + mod.id + '" autocomplete="off" spellcheck="false" placeholder="syl-la-bes">' +
            '<button type="submit">Entrer la clé</button><div class="out" aria-live="polite"></div>';
          f.addEventListener("submit", (ev) => { ev.preventDefault(); tryKey(mod.id, f.querySelector("input").value, f.querySelector(".out")); });
          li.appendChild(f);
        }
        ul.appendChild(li);
      }
      card.appendChild(ul);
      root.appendChild(card);
    }
    renderTable(p);
  }

  function renderTable(p) {
    const tb = document.getElementById("progress-rows");
    if (!tb || !window.PARCOURS) return;
    tb.innerHTML = "";
    const mods = window.PARCOURS.flatMap((s) => s.modules).filter((m) => moduleState(m, p) !== "verrouille");
    for (const mod of mods) {
      const m = p.modules[mod.id] || {};
      const tr = document.createElement("tr");
      tr.dataset.module = mod.id;
      const rev = m.debut ? [1, 7, 30].map((n) => addDays(m.debut, n)).join(" · ") : "—";
      const cle = p.cles[mod.id] ? (p.cles[mod.id].ouvert_le || "—") + " (" + p.cles[mod.id].essais + " essai·s)" : "—";
      tr.innerHTML =
        "<td>" + mod.id + "</td>" +
        '<td><input type="date" data-f="debut" value="' + (m.debut || "") + '" aria-label="début ' + mod.id + '"></td>' +
        '<td><input type="number" min="0" data-f="page_blanche_min" value="' + (m.page_blanche_min ?? "") + '" aria-label="page blanche (min) ' + mod.id + '"></td>' +
        '<td><input type="number" min="0" max="100" data-f="quiz" value="' + (m.quiz ?? "") + '" aria-label="quiz % ' + mod.id + '"></td>' +
        '<td><input type="number" min="0" max="100" data-f="anki_j1" value="' + (m.anki_j1 ?? "") + '" aria-label="Anki J+1 % ' + mod.id + '"></td>' +
        '<td><input type="number" min="0" max="100" data-f="anki_j7" value="' + (m.anki_j7 ?? "") + '" aria-label="Anki J+7 % ' + mod.id + '"></td>' +
        '<td><input type="number" min="0" max="100" data-f="anki_j30" value="' + (m.anki_j30 ?? "") + '" aria-label="Anki J+30 % ' + mod.id + '"></td>' +
        '<td><input type="number" min="0" max="20" step="0.5" data-f="explication" value="' + (m.explication ?? "") + '" aria-label="explication /20 ' + mod.id + '"></td>' +
        '<td><input type="checkbox" data-f="recitation" ' + (m.recitation ? "checked" : "") + ' aria-label="récitation ' + mod.id + '"></td>' +
        "<td>" + rev + "</td><td>" + cle + "</td>";
      tr.querySelectorAll("input").forEach((inp) => inp.addEventListener("change", () => {
        const pp = loadProgress();
        const mm = (pp.modules[mod.id] = pp.modules[mod.id] || {});
        const f = inp.dataset.f;
        mm[f] = inp.type === "checkbox" ? inp.checked : inp.type === "number" ? (inp.value === "" ? null : Number(inp.value)) : inp.value;
        saveProgress(pp); renderDashboard();
      }));
      tb.appendChild(tr);
    }
  }

  /* ---------------------------------------------------------- initialisation */
  document.addEventListener("DOMContentLoaded", () => {
    applyTheme(document.documentElement.getAttribute("data-theme"));
    const tbtn = document.getElementById("theme-toggle");
    if (tbtn) tbtn.addEventListener("click", () => {
      const t = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      store.set(THEME_KEY, t); applyTheme(t);
    });

    document.querySelectorAll(".code").forEach((box) => {
      const b = document.createElement("button");
      b.className = "copy"; b.type = "button"; b.textContent = "Copier";
      b.setAttribute("aria-label", "Copier le code");
      b.addEventListener("click", () => copyText(box.querySelector("pre").innerText));
      box.appendChild(b);
    });
    document.querySelectorAll("[data-copy-from]").forEach((b) => b.addEventListener("click", () => {
      const src = document.getElementById(b.dataset.copyFrom);
      copyText(src.value !== undefined && src.tagName === "TEXTAREA" ? src.value : src.innerText);
    }));

    const zoom = document.createElement("div");
    zoom.className = "zoom"; zoom.setAttribute("role", "dialog"); zoom.setAttribute("aria-label", "Capture agrandie");
    zoom.innerHTML = "<img alt=''>";
    zoom.addEventListener("click", () => zoom.classList.remove("open"));
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") zoom.classList.remove("open"); });
    document.body.appendChild(zoom);
    document.querySelectorAll("figure.cap img").forEach((img) => img.addEventListener("click", () => {
      zoom.querySelector("img").src = img.src; zoom.querySelector("img").alt = img.alt; zoom.classList.add("open");
    }));

    document.querySelectorAll("[data-reveal]").forEach((b) => b.addEventListener("click", () => {
      const list = document.getElementById(b.dataset.reveal);
      const next = list.querySelector("li[hidden]");
      if (next) next.hidden = false;
      if (!list.querySelector("li[hidden]")) { b.disabled = true; b.textContent = "Tous les indices sont affichés"; }
    }));

    const exp = document.getElementById("export-json");
    if (exp) exp.addEventListener("click", () => {
      const data = JSON.stringify(loadProgress(), null, 1);
      window.__lastExport = data;
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([data], { type: "application/json" }));
      a.download = "progress.json"; document.body.appendChild(a); a.click(); a.remove();
    });
    const imp = document.getElementById("import-json");
    if (imp) imp.addEventListener("change", async () => {
      const f = imp.files[0]; if (!f) return;
      try {
        const data = JSON.parse(await f.text());
        if (data.version !== 1 || typeof data.modules !== "object") throw new Error("format");
        saveProgress(data); renderDashboard(); toast("Progression importée ✔");
      } catch (e) { toast("Fichier JSON invalide"); }
    });
    // Sur mobile, le sommaire est replié par défaut.
    if (window.matchMedia && matchMedia("(max-width: 860px)").matches) {
      document.querySelectorAll("details.toc-fold").forEach((d) => (d.open = false));
    }
    renderDashboard();
  });
})();
