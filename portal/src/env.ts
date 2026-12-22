// Ce que le portail lit dans la page : données publiques générées par scripts/build_guides_data.py
// (window.PARCOURS, window.GATES, window.SEALED_BLOCKS), blocs chiffrés chargés à la demande
// (window.LOCKED_BLOCKS), localStorage.
import type { Gate, PorteDeps, SealedBlock } from "./lib/porte";
import { today, type Scenario } from "./lib/progress";
import { browserKV, createProgressStore, THEME_KEY } from "./lib/store";

declare global {
  interface Window {
    PARCOURS?: Scenario[];
    GATES?: Record<string, Gate>;
    SEALED_BLOCKS?: string[];
    LOCKED_BLOCKS?: Record<string, SealedBlock>;
    __porte?: unknown;
    __lastExport?: string;
  }
}

export const progressStore = createProgressStore(browserKV);
// Une modification faite dans un autre onglet (guide ou portail) met ce tableau de bord à jour.
window.addEventListener("storage", (e) => {
  if (e.key === null || e.key === "llmfs-progress-v1") progressStore.notify();
});

/**
 * Un fichier par bloc chiffré (assets/locked/<bloc>.js), chargé par une balise <script> : marche
 * aussi en file://, où fetch est refusé. Un bloc déjà présent (tests) est réutilisé.
 */
export function loadSealed(blockId: string): Promise<SealedBlock | null> {
  const have = window.LOCKED_BLOCKS?.[blockId];
  if (have) return Promise.resolve(have);
  return new Promise((resolve) => {
    const s = document.createElement("script");
    s.src = "assets/locked/" + encodeURIComponent(blockId) + ".js";
    s.onload = () => resolve(window.LOCKED_BLOCKS?.[blockId] ?? null);
    s.onerror = () => {
      s.remove();
      resolve(null);
    };
    document.head.appendChild(s);
  });
}

export function porteDeps(onStep?: (message: string) => void): PorteDeps {
  return {
    gates: window.GATES ?? {}, // relu à chaque saisie
    isKnown: (id) => Boolean(window.LOCKED_BLOCKS?.[id]) || (window.SEALED_BLOCKS ?? []).includes(id),
    loadSealed,
    progress: progressStore,
    today,
    onStep,
  };
}

export type Theme = "light" | "dark";

export function initialTheme(): Theme {
  const saved = browserKV.get(THEME_KEY);
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function applyTheme(t: Theme, remember: boolean): void {
  document.documentElement.setAttribute("data-theme", t);
  if (remember) browserKV.set(THEME_KEY, t); // même clé que les guides : le thème suit d'une page à l'autre
}
