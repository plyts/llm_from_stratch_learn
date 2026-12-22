// Déroulé d'une saisie de clé, tel que l'élève le voit : étapes, puis résultat affichable.
import { porteDeps } from "./env";
import { buildPreview, openBlock } from "./lib/porte";

export type KeyView =
  | { kind: "step"; text: string }
  | { kind: "no-gate" }
  | { kind: "bad"; essais: number }
  | { kind: "not-produced" }
  | { kind: "missing" }
  | { kind: "error"; message: string }
  | { kind: "opened"; nfiles: number; html: string | null; previewUrl: string | null };

export const isSuccess = (v: KeyView): boolean =>
  v.kind === "not-produced" || v.kind === "missing" || v.kind === "opened";

export async function runKey(blockId: string, keyText: string, show: (v: KeyView) => void): Promise<KeyView> {
  let view: KeyView;
  try {
    const r = await openBlock(blockId, keyText, porteDeps((text) => show({ kind: "step", text })));
    if (r.kind === "opened") {
      let previewUrl: string | null = null;
      if (r.html) {
        const base = location.href.replace(/[^/]*$/, "");
        const page = buildPreview(r.files, r.html, base);
        previewUrl = URL.createObjectURL(new Blob([page], { type: "text/html" }));
      }
      view = { kind: "opened", nfiles: Object.keys(r.files).length, html: r.html, previewUrl };
    } else {
      view = r;
    }
  } catch (e) {
    view = { kind: "error", message: e instanceof Error ? e.message : String(e) };
  }
  show(view);
  return view;
}
