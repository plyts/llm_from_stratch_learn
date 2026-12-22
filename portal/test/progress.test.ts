// Tests écrits AVANT src/lib/progress.ts et src/lib/store.ts : règles du tableau de bord.
import { describe, expect, it, vi } from "vitest";
import {
  addDays,
  emptyProgress,
  isValidated,
  moduleState,
  parseProgress,
  revisionDates,
  type Module,
  type Progress,
} from "../src/lib/progress";
import { createProgressStore, memoryKV, PROGRESS_KEY } from "../src/lib/store";

const I1: Module = { id: "I-1", titre: "Environnement", ouvert_par: null, produit: true, fichier: "I-1.html" };
const I2: Module = { id: "I-2", titre: "Remise à niveau", ouvert_par: "I-1", produit: true, fichier: "I-2.html" };

function withModule(m: Record<string, unknown>, cles: Progress["cles"] = {}): Progress {
  return { ...emptyProgress(), modules: { "I-1": m, "I-2": m }, cles };
}
const OK = { page_blanche_min: 42, anki_j1: 95, explication: 17, recitation: true };

describe("dates de révision", () => {
  it("J+1, J+7, J+30 en UTC, à travers un changement de mois et d'année", () => {
    expect(addDays("2026-12-09", 1)).toBe("2026-12-10");
    expect(addDays("2026-12-09", 7)).toBe("2026-12-16");
    expect(addDays("2026-12-09", 30)).toBe("2027-01-08");
    expect(addDays("2028-02-28", 1)).toBe("2028-02-29"); // année bissextile
    expect(revisionDates("2026-12-09")).toEqual(["2026-12-10", "2026-12-16", "2027-01-08"]);
    expect(revisionDates(undefined)).toBeNull();
  });
});

describe("moduleState", () => {
  it("I-1 est toujours ouvert ; un module sans clé ouverte est verrouillé", () => {
    expect(moduleState(I1, emptyProgress())).toBe("en-cours");
    expect(moduleState(I2, emptyProgress())).toBe("verrouille");
    expect(moduleState(I2, withModule({}, { "I-2": { essais: 3 } }))).toBe("verrouille");
    expect(moduleState(I2, withModule({}, { "I-2": { essais: 1, ouvert_le: "2026-12-10" } }))).toBe("en-cours");
  });
  it("validé seulement si les quatre épreuves sont réussies", () => {
    expect(moduleState(I1, withModule(OK))).toBe("valide");
    for (const [f, v] of [
      ["page_blanche_min", 0],
      ["page_blanche_min", null],
      ["anki_j1", 89],
      ["explication", 15.5],
      ["recitation", false],
    ] as const) {
      expect(isValidated({ ...OK, [f]: v }), `${f}=${v}`).toBe(false);
    }
    expect(isValidated({ ...OK, anki_j1: 90, explication: 16 })).toBe(true); // bornes incluses
  });
});

describe("parseProgress (import JSON)", () => {
  it("accepte un export du tableau de bord", () => {
    const p = { ...emptyProgress(), modules: { "I-1": OK } };
    expect(parseProgress(JSON.stringify(p)).modules["I-1"]).toEqual(OK);
  });
  it.each([
    ["{", "JSON illisible"],
    ['{"version": 2, "modules": {}}', "version inconnue"],
    ['{"version": 1, "modules": 3}', "modules absent"],
    ['{"version": 1}', "modules absent"],
    ["null", "pas un objet"],
  ])("refuse %j (%s)", (text) => {
    expect(() => parseProgress(text)).toThrow();
  });
  it("complète cles et secours absents", () => {
    const p = parseProgress('{"version": 1, "modules": {}}');
    expect(p.cles).toEqual({});
    expect(p.secours).toEqual([]);
  });
});

describe("createProgressStore", () => {
  it("progression vide si rien n'est stocké ou si le stockage est illisible", () => {
    expect(createProgressStore(memoryKV()).load()).toEqual(emptyProgress());
    const kv = memoryKV();
    kv.set(PROGRESS_KEY, "{pas du json");
    expect(createProgressStore(kv).load()).toEqual(emptyProgress());
  });
  it("save écrit dans le stockage (clé partagée avec les guides) et prévient les abonnés", () => {
    const kv = memoryKV();
    const store = createProgressStore(kv);
    const seen = vi.fn();
    const off = store.subscribe(seen);
    const p = withModule(OK);
    store.save(p);
    expect(JSON.parse(kv.get(PROGRESS_KEY) ?? "null")).toEqual(p);
    expect(seen).toHaveBeenCalledTimes(1);
    expect(store.load()).toEqual(p);
    off();
    store.save(emptyProgress());
    expect(seen).toHaveBeenCalledTimes(1);
  });
  it("snapshot stable tant que rien n'a changé (exigé par useSyncExternalStore)", () => {
    const store = createProgressStore(memoryKV());
    store.save(withModule(OK));
    expect(store.snapshot()).toBe(store.snapshot());
  });
  it("un stockage refusé (aperçu blob:, visualiseur) ne lève pas d'exception", () => {
    const refused = { get: () => null, set: () => false };
    const store = createProgressStore(refused);
    expect(() => store.save(withModule(OK))).not.toThrow();
    expect(store.load()).toEqual(emptyProgress());
  });
});
