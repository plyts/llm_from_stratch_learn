// Vérification d'une clé et ouverture d'un bloc scellé par portelib (Python), hors ligne :
// PBKDF2-SHA256 puis AES-256-GCM (WebCrypto), archive tar.gz. Mêmes formats que `porte.py open`.

export interface KdfRecord {
  kdf?: string;
  iter: number;
  salt: string;
  hash: string;
}

export interface SealedArchive {
  iter: number;
  salt: string;
  nonce: string;
  aad?: string;
  ct: string;
}

type Bytes = Uint8Array<ArrayBuffer>;

export const b64 = (s: string): Bytes => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

export function toB64(u8: Uint8Array): string {
  // Par tranches : String.fromCharCode(...u8) dépasserait la pile sur une capture de plusieurs Mo.
  let s = "";
  for (let i = 0; i < u8.length; i += 0x8000) {
    s += String.fromCharCode.apply(null, Array.from(u8.subarray(i, i + 0x8000)));
  }
  return btoa(s);
}

/** « KA LO_test » -> « ka-lo-test » : la clé tolère espaces, soulignés et majuscules. */
export function normalizeKey(t: string): string {
  return t.trim().toLowerCase().replace(/[_ ]/g, "-").split("-").filter(Boolean).join("-");
}

async function deriveBits(secret: string, saltB64: string, iter: number): Promise<Bytes> {
  const base = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    "PBKDF2",
    false,
    ["deriveBits"],
  );
  const bits = await crypto.subtle.deriveBits(
    { name: "PBKDF2", hash: "SHA-256", salt: b64(saltB64), iterations: iter },
    base,
    256,
  );
  return new Uint8Array(bits);
}

/** Compare en temps constant le hachage salé de la clé à celui de la porte. */
export async function keyMatches(key: string, rec: KdfRecord): Promise<boolean> {
  const bits = await deriveBits(key, rec.salt, rec.iter);
  const ref = b64(rec.hash);
  if (bits.length !== ref.length) return false;
  let diff = 0;
  for (let i = 0; i < ref.length; i++) diff |= bits[i] ^ ref[i];
  return diff === 0;
}

export async function unseal(blob: SealedArchive, secret: string): Promise<Bytes> {
  const raw = await deriveBits(secret, blob.salt, blob.iter);
  const key = await crypto.subtle.importKey("raw", raw, "AES-GCM", false, ["decrypt"]);
  const params: AesGcmParams = { name: "AES-GCM", iv: b64(blob.nonce) };
  if (blob.aad) params.additionalData = new TextEncoder().encode(blob.aad);
  return new Uint8Array(await crypto.subtle.decrypt(params, key, b64(blob.ct)));
}

export async function gunzip(bytes: Bytes): Promise<Bytes> {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** Lecteur tar minimal : fichiers ordinaires, champ prefix (ustar), noms longs pax (« x »). */
export function untar(bytes: Uint8Array): Record<string, Uint8Array> {
  const files: Record<string, Uint8Array> = {};
  const dec = new TextDecoder();
  const field = (a: number, b: number, h: Uint8Array) => dec.decode(h.subarray(a, b)).replace(/\0.*$/s, "");
  let off = 0;
  let paxName: string | null = null;
  while (off + 512 <= bytes.length) {
    const h = bytes.subarray(off, off + 512);
    if (h.every((x) => x === 0)) break;
    let name = field(0, 100, h);
    const prefix = field(345, 500, h);
    if (prefix) name = prefix + "/" + name;
    const size = parseInt(field(124, 136, h).trim() || "0", 8);
    const type = String.fromCharCode(h[156]);
    const data = bytes.subarray(off + 512, off + 512 + size);
    if (type === "x") {
      const m = dec.decode(data).match(/\d+ path=([^\n]*)\n/);
      paxName = m ? m[1] : null;
    } else if (type === "0" || type === "\0") {
      files[paxName || name] = data;
      paxName = null;
    }
    off += 512 + Math.ceil(size / 512) * 512;
  }
  return files;
}
