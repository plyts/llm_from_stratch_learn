// Point d'entrée du portail : rendu React dans #portal-root, et petite API pour les tests de
// l'interface (window.__porte), identique à celle de l'ancien app.js.
import { flushSync } from "react-dom";
import { createRoot, type Root } from "react-dom/client";
import { App } from "./App";
import { KeyResult } from "./components/KeyResult";
import { applyTheme, initialTheme, loadSealed } from "./env";
import { isSuccess, runKey } from "./keyflow";
import { normalizeKey } from "./lib/crypto";

applyTheme(initialTheme(), false); // avant le premier rendu : pas d'éclair de l'autre thème

const roots = new WeakMap<HTMLElement, Root>();

/** Saisie d'une clé hors du tableau de bord : le résultat est rendu dans `out`. */
async function tryKey(blockId: string, keyText: string, out: HTMLElement): Promise<boolean> {
  let root = roots.get(out);
  if (!root) {
    root = createRoot(out);
    roots.set(out, root);
  }
  const r = root;
  const v = await runKey(blockId, keyText, (view) =>
    flushSync(() => r.render(<KeyResult view={view} blockId={blockId} />)),
  );
  return isSuccess(v);
}

window.__porte = { tryKey, normalizeKey, loadSealed };

const container = document.getElementById("portal-root");
if (container) createRoot(container).render(<App />);
