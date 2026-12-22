// Saisie d'une clé : compte l'essai, vérifie la clé contre la porte qui mène au bloc, puis charge
// et déchiffre le bloc s'il est déjà produit. Aucune dépendance au DOM : testé sous Node.
import { gunzip, keyMatches, normalizeKey, toB64, unseal, untar, type KdfRecord, type SealedArchive } from "./crypto";
import type { ProgressStore } from "./store";

export interface Gate {
  bloc_suivant: string;
  cle: KdfRecord;
}

export interface SealedBlock {
  bloc: string;
  ouvert_par?: string;
  archive: SealedArchive;
}

export interface PorteDeps {
  gates: Record<string, Gate>;
  /** Le bloc est-il produit (scellé dans le dépôt, ou déjà chargé) ? */
  isKnown(blockId: string): boolean;
  loadSealed(blockId: string): Promise<SealedBlock | null>;
  progress: ProgressStore;
  today(): string;
  onStep?(message: string): void;
}

export type KeyOutcome =
  | { kind: "no-gate" }
  | { kind: "bad"; essais: number }
  | { kind: "not-produced" }
  | { kind: "missing" }
  | { kind: "opened"; key: string; files: Record<string, Uint8Array>; html: string | null };

export async function openBlock(blockId: string, keyText: string, deps: PorteDeps): Promise<KeyOutcome> {
  const gateId = Object.keys(deps.gates).find((g) => deps.gates[g].bloc_suivant === blockId);
  const p = deps.progress.load();
  const rec = (p.cles[blockId] = p.cles[blockId] ?? { essais: 0 });
  rec.essais += 1;
  deps.progress.save(p);
  if (!gateId) return { kind: "no-gate" };
  const key = normalizeKey(keyText);
  deps.onStep?.("Vérification…");
  if (!(await keyMatches(key, deps.gates[gateId].cle))) return { kind: "bad", essais: rec.essais };
  // Relire : la progression a pu changer pendant le calcul PBKDF2 (autre saisie, autre onglet).
  const p2 = deps.progress.load();
  p2.cles[blockId] = { ...(p2.cles[blockId] ?? { essais: rec.essais }), ouvert_le: deps.today() };
  deps.progress.save(p2);
  if (!deps.isKnown(blockId)) return { kind: "not-produced" };
  deps.onStep?.("Chargement du bloc chiffré…");
  const sealed = await deps.loadSealed(blockId);
  if (!sealed) return { kind: "missing" };
  const files = untar(await gunzip(await unseal(sealed.archive, key)));
  const html = Object.keys(files).find((n) => n.startsWith("guides/") && n.endsWith(".html")) ?? null;
  return { kind: "opened", key, files, html };
}

const IMAGE_MIME: Record<string, string> = {
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  webp: "image/webp",
  svg: "image/svg+xml",
};

/**
 * Page d'aperçu du guide déchiffré : <base> pour que assets/ se résolve depuis guides/, et les
 * captures du bloc intégrées en URL data:, comme `porte.py open`. (Une URL blob: ne marcherait
 * pas : refusée depuis file://, et révoquée dès que le portail est quitté.)
 */
export function buildPreview(files: Record<string, Uint8Array>, html: string, baseHref: string): string {
  const page = new TextDecoder().decode(files[html]).replace("<head>", `<head><base href="${baseHref}">`);
  return page.replace(/src="\.\.\/(captures\/[^"]+)"/g, (m, rel: string) => {
    const mime = IMAGE_MIME[(rel.split(".").pop() ?? "").toLowerCase()];
    return files[rel] && mime ? `src="data:${mime};base64,${toB64(files[rel])}" data-capture="${rel}"` : m;
  });
}
