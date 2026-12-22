/* Guide LLM from scratch — comportements communs des guides (hors ligne, sans dépendance) :
   thème clair/sombre mémorisé, boutons copier, zoom des captures, indices gradués.
   Le portail (guides/index.html : parcours, clés, tableau de bord) est une application React,
   compilée depuis portal/ dans assets/portal.js ; il partage les clés de localStorage ci-dessous. */
(function () {
  "use strict";
  const THEME_KEY = "llmfs-theme";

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

    // Sur mobile, le sommaire est replié par défaut.
    if (window.matchMedia && matchMedia("(max-width: 860px)").matches) {
      document.querySelectorAll("details.toc-fold").forEach((d) => (d.open = false));
    }
  });
})();
