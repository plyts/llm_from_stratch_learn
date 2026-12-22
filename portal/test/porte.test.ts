// Tests écrits AVANT src/lib/porte.ts : saisie d'une clé dans le portail.
import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { buildPreview, openBlock, type PorteDeps } from "../src/lib/porte";
import { createProgressStore, memoryKV } from "../src/lib/store";

const fixture = JSON.parse(
  readFileSync(new URL("../../tests/ui/fixture.json", import.meta.url), "utf8"),
);

function deps(over: Partial<PorteDeps> = {}): PorteDeps {
  return {
    gates: fixture.gates,
    isKnown: (id) => id === "I-2",
    loadSealed: async (id) => fixture.blocks[id] ?? null,
    progress: createProgressStore(memoryKV()),
    today: () => "2026-12-22",
    ...over,
  };
}

describe("openBlock", () => {
  it("mauvaise clé : refusée, essai compté, bloc non ouvert", async () => {
    const d = deps();
    const r = await openBlock("I-2", "ma-mau-vai-se", d);
    expect(r).toEqual({ kind: "bad", essais: 1 });
    expect(d.progress.load().cles["I-2"]).toEqual({ essais: 1 });
    expect((await openBlock("I-2", "encore-faux", d)).kind).toBe("bad");
    expect(d.progress.load().cles["I-2"].essais).toBe(2);
  });
  it("bonne clé (espaces, majuscules) : bloc déchiffré, date d'ouverture notée", async () => {
    const d = deps();
    const steps: string[] = [];
    const r = await openBlock("I-2", " KA LO-test ", { ...d, onStep: (s) => steps.push(s) });
    expect(r.kind).toBe("opened");
    if (r.kind !== "opened") return;
    expect(Object.keys(r.files)).toHaveLength(3);
    expect(r.html).toBe("guides/I-2.html");
    expect(r.key).toBe("ka-lo-test");
    expect(d.progress.load().cles["I-2"]).toEqual({ essais: 1, ouvert_le: "2026-12-22" });
    expect(steps).toEqual(["Vérification…", "Chargement du bloc chiffré…"]);
  });
  it("bonne clé pour un bloc pas encore produit : clé acceptée, rien à charger", async () => {
    const load = vi.fn();
    const r = await openBlock("I-2", "ka-lo-test", deps({ isKnown: () => false, loadSealed: load }));
    expect(r).toEqual({ kind: "not-produced" });
    expect(load).not.toHaveBeenCalled();
  });
  it("bonne clé mais fichier du bloc introuvable (page ouverte hors de guides/)", async () => {
    const r = await openBlock("I-2", "ka-lo-test", deps({ loadSealed: async () => null }));
    expect(r).toEqual({ kind: "missing" });
  });
  it("aucune porte ne mène à ce bloc", async () => {
    const d = deps();
    expect(await openBlock("S9-9", "x", d)).toEqual({ kind: "no-gate" });
    expect(d.progress.load().cles["S9-9"]).toEqual({ essais: 1 });
  });
});

describe("buildPreview", () => {
  it("ajoute <base> et intègre les captures du bloc en URL data: (chemin d'origine gardé)", () => {
    const enc = new TextEncoder();
    const files = {
      "guides/I-2.html": enc.encode(
        '<html><head><title>t</title></head><body><img src="../captures/A.png"><img src="../captures/absente.png"></body></html>',
      ),
      "captures/A.png": new Uint8Array([137, 80, 78, 71]),
    };
    const page = buildPreview(files, "guides/I-2.html", "file:///depot/guides/");
    expect(page).toContain('<head><base href="file:///depot/guides/">');
    expect(page).toContain('src="data:image/png;base64,iVBORw==" data-capture="captures/A.png"');
    expect(page).toContain('src="../captures/absente.png"'); // absente du bloc : laissée telle quelle
  });
});
