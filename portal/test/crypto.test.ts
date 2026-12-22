// Tests écrits AVANT src/lib/crypto.ts. Le bloc factice (tests/ui/fixture.json) est scellé par
// Python (portelib) avec une clé de test connue : le portail doit l'ouvrir exactement comme
// `porte.py open`, avec WebCrypto (présent dans Node 22 comme dans le navigateur).
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { gunzip, keyMatches, normalizeKey, toB64, b64, unseal, untar } from "../src/lib/crypto";

const fixture = JSON.parse(
  readFileSync(new URL("../../tests/ui/fixture.json", import.meta.url), "utf8"),
);

describe("normalizeKey", () => {
  it.each([
    [" KA LO-test ", "ka-lo-test"],
    ["Ab__cd  ef", "ab-cd-ef"],
    ["--a--b--", "a-b"],
    ["syl-la-bes", "syl-la-bes"],
  ])("%j -> %j", (raw, norm) => {
    expect(normalizeKey(raw)).toBe(norm);
  });
});

describe("base64", () => {
  it("aller-retour sur 200 000 octets (par tranches, sans dépasser la pile)", () => {
    const u8 = new Uint8Array(200_000).map((_, i) => (i * 7919) % 256);
    expect(b64(toB64(u8))).toEqual(u8);
  });
});

describe("keyMatches", () => {
  const rec = fixture.gates["I-1"].cle;
  it("accepte la clé de la porte factice", async () => {
    expect(await keyMatches(normalizeKey(fixture.key), rec)).toBe(true);
  });
  it("refuse une autre clé", async () => {
    expect(await keyMatches("ka-lo-faux", rec)).toBe(false);
  });
});

describe("unseal + gunzip + untar", () => {
  it("ouvre le bloc factice scellé par Python : 3 fichiers, guide et capture compris", async () => {
    const block = fixture.blocks["I-2"];
    const files = untar(await gunzip(await unseal(block.archive, normalizeKey(fixture.key))));
    const names = Object.keys(files).sort();
    expect(names).toHaveLength(3);
    expect(names).toContain("guides/I-2.html");
    expect(names).toContain("captures/CAP-TEST-FIXTURE.png");
    const png = files["captures/CAP-TEST-FIXTURE.png"];
    expect(Array.from(png.subarray(1, 4))).toEqual([0x50, 0x4e, 0x47]); // « PNG »
  });
  it("une mauvaise clé lève une erreur (étiquette AES-GCM invalide)", async () => {
    await expect(unseal(fixture.blocks["I-2"].archive, "ka-lo-faux")).rejects.toThrow();
  });
});

// Petit écrivain tar (ustar) : en-têtes de 512 octets, champ prefix, enregistrement pax « x ».
function tarHeader(name: string, size: number, type: string, prefix = ""): Uint8Array {
  const h = new Uint8Array(512);
  const enc = new TextEncoder();
  h.set(enc.encode(name).subarray(0, 100), 0);
  h.set(enc.encode(size.toString(8).padStart(11, "0") + "\0"), 124);
  h[156] = type.charCodeAt(0);
  h.set(enc.encode("ustar\0"), 257);
  h.set(enc.encode(prefix).subarray(0, 155), 345);
  return h;
}
function tarFile(name: string, data: Uint8Array, type = "0", prefix = ""): Uint8Array[] {
  const pad = new Uint8Array((512 - (data.length % 512)) % 512);
  return [tarHeader(name, data.length, type, prefix), data, pad];
}
function concat(parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

describe("untar", () => {
  const enc = new TextEncoder();
  it("lit les noms simples, le champ prefix et les noms longs pax", () => {
    const long = "companions/notebooklm/S3-7/" + "x".repeat(120) + ".md";
    const pax = enc.encode(`${("path=" + long).length + 4} path=${long}\n`);
    const tar = concat([
      ...tarFile("a.txt", enc.encode("alpha")),
      ...tarFile("b.txt", enc.encode("beta"), "0", "guides/sous"),
      ...tarFile("PaxHeader", pax, "x"),
      ...tarFile("tronque", enc.encode("gamma")),
      ...tarFile("dossier", new Uint8Array(0), "5"),
      new Uint8Array(1024),
    ]);
    const files = untar(tar);
    expect(Object.keys(files).sort()).toEqual(["a.txt", "guides/sous/b.txt", long].sort());
    expect(new TextDecoder().decode(files["a.txt"])).toBe("alpha");
    expect(new TextDecoder().decode(files[long])).toBe("gamma");
  });
  it("s'arrête au premier bloc nul et ignore les dossiers", () => {
    const tar = concat([...tarFile("d", new Uint8Array(0), "5"), new Uint8Array(1024)]);
    expect(untar(tar)).toEqual({});
  });
});
