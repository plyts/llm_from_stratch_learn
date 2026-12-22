// Règles du tableau de bord : état d'un module, dates de révision, format de l'export JSON
// (le même que progress/progress.json, version 1).

export interface Module {
  id: string;
  titre: string;
  ouvert_par: string | null;
  produit: boolean;
  fichier: string | null;
}

export interface Scenario {
  id: string;
  titre: string;
  couleur: string;
  modules: Module[];
}

export interface ModuleProgress {
  debut?: string;
  page_blanche_min?: number | null;
  quiz?: number | null;
  anki_j1?: number | null;
  anki_j7?: number | null;
  anki_j30?: number | null;
  explication?: number | null;
  recitation?: boolean;
  [champ: string]: unknown;
}

export interface KeyRecord {
  essais: number;
  ouvert_le?: string;
}

export interface Progress {
  version: 1;
  modules: Record<string, ModuleProgress>;
  cles: Record<string, KeyRecord>;
  secours: unknown[];
}

export type ModuleState = "verrouille" | "en-cours" | "valide";

export const STATE_LABEL: Record<ModuleState, string> = {
  verrouille: "verrouillé",
  "en-cours": "en cours",
  valide: "validé",
};

export const emptyProgress = (): Progress => ({ version: 1, modules: {}, cles: {}, secours: [] });

/** Lit un export (texte JSON) ; lève une erreur si ce n'est pas une progression version 1. */
export function parseProgress(text: string): Progress {
  const data = JSON.parse(text) as Partial<Progress> | null;
  if (!data || typeof data !== "object") throw new Error("format : objet attendu");
  if (data.version !== 1) throw new Error("format : version 1 attendue");
  if (!data.modules || typeof data.modules !== "object") throw new Error("format : modules attendu");
  return { version: 1, modules: data.modules, cles: data.cles ?? {}, secours: data.secours ?? [] };
}

export function addDays(iso: string, n: number): string {
  const d = new Date(iso + "T00:00:00Z");
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}

export const today = (): string => new Date().toISOString().slice(0, 10);

export function revisionDates(debut: string | undefined): string[] | null {
  return debut ? [1, 7, 30].map((n) => addDays(debut, n)) : null;
}

/** Les quatre épreuves : page blanche faite, Anki J+1 ≥ 90 %, explication ≥ 16/20, récitation. */
export function isValidated(m: ModuleProgress): boolean {
  return (
    (m.page_blanche_min ?? 0) > 0 &&
    (m.explication ?? 0) >= 16 &&
    (m.anki_j1 ?? 0) >= 90 &&
    m.recitation === true
  );
}

export function moduleState(mod: Module, p: Progress): ModuleState {
  const open = mod.ouvert_par === null || Boolean(p.cles[mod.id]?.ouvert_le);
  if (!open) return "verrouille";
  return isValidated(p.modules[mod.id] ?? {}) ? "valide" : "en-cours";
}
