"""Blocs d'essai de porte-rs, scellés par portelib (Python) : l'oracle des tests cargo.

    uv run python scripts/porte_rs_fixtures.py           # (ré)écrit rust/porte-rs/tests/fixtures/
    uv run python scripts/porte_rs_fixtures.py --check   # échoue si les fichiers ne sont plus à jour

Les clés de ces blocs sont des clés d'essai, écrites en clair dans `cles_essai.txt` : elles
n'ouvrent aucun vrai bloc du parcours. Sel et nonce sont fixés pour que les fichiers soient
reproductibles ; les vrais blocs, eux, sont scellés avec des octets aléatoires (`crypto.seal`).

- T-1 (ouvert par la porte T-0) : un guide qui cite des captures, une capture, un nom accentué
  et un chemin de plus de 100 caractères (en-têtes PAX), comme `core._tar_dir`, plus un en-tête
  PAX global ;
- T-2 n'est pas scellé : la porte T-1 dit seulement si la clé est la bonne ;
- T-8 contient un lien symbolique, T-9 un chemin qui sort du dossier : refusés.

`attendu/T-1/` est ce que portelib extrait (`tarfile`, filtre « data ») puis intègre au guide
(`pagebuild.inline_captures`).
"""

from __future__ import annotations

import gzip
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: E402
from portelib import crypto, pagebuild  # noqa: E402

OUT = ROOT / "rust" / "porte-rs" / "tests" / "fixtures"
ITER = 2_000  # les vraies portes : crypto.KDF_ITERATIONS ; porte-rs lit « iter » dans le fichier
CLES = {"T-0": "essai-rust-un-deux", "T-1": "essai-rust-trois-quatre"}

LONG = "companions/" + "/".join(["dossier-assez-long-pour-pax"] * 4) + "/fichier.md"
FICHIERS_T1 = {
    "guides/T-1.html": (
        '<p><img src="../captures/CAP-T-001.png" alt="capture"></p>\n'
        '<p><img src="../captures/ui/CAP-T-002.webp" alt="interface"></p>\n'
        '<p><img src="../captures/absente.png" alt="manque : lien gardé"></p>\n'
        '<p><img src="../captures/raw/../CAP-T-001.png" alt="« .. » : lien gardé"></p>\n'
        '<p><img src="../captures/avec espace.png" alt="hors motif : lien gardé"></p>\n'
    ).encode(),
    "captures/CAP-T-001.png": b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 3,
    "captures/ui/CAP-T-002.webp": b"RIFF\x10\x00\x00\x00WEBPVP8 " + b"\x00\x7f" * 40,
    "captures/raw/CAP-T-001.txt": b"$ commande\nsortie : 3 2\n",
    "companions/anki/T-1 évaluation.csv": "recto;verso;étiquette\n".encode(),
    LONG: b"chemin long\n",
}


def _sel(n: int, depart: int) -> bytes:
    return bytes((depart + i) % 256 for i in range(n))


def _tar(entrees: list[tarfile.TarInfo | tuple[str, bytes]], globaux: dict | None = None) -> bytes:
    """tar.gz déterministe au format PAX (comme `core._tar_dir`), mtime du gzip à 0.

    `globaux` : un en-tête PAX global en tête d'archive (tarfile le consomme, ce n'est pas un
    membre ; porte-rs doit faire de même).
    """
    brut = io.BytesIO()
    with tarfile.open(
        fileobj=brut, mode="w", format=tarfile.PAX_FORMAT, pax_headers=globaux or {}
    ) as tar:
        for e in entrees:
            if isinstance(e, tarfile.TarInfo):
                tar.addfile(e)
                continue
            nom, data = e
            info = tarfile.TarInfo(nom)
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            tar.addfile(info, io.BytesIO(data))
    sortie = io.BytesIO()
    with gzip.GzipFile(fileobj=sortie, mode="wb", mtime=0) as gz:
        gz.write(brut.getvalue())
    return sortie.getvalue()


def _sceller(clair: bytes, cle: str, bloc: str, graine: int) -> dict:
    sel, nonce = _sel(crypto.SALT_BYTES, graine), _sel(crypto.NONCE_BYTES, graine + 100)
    aad = f"bloc/{bloc}"
    ct = AESGCM(crypto.derive_key(cle, sel, ITER)).encrypt(nonce, clair, aad.encode())
    blob = {
        "kdf": "pbkdf2-sha256",
        "iter": ITER,
        "salt": crypto.b64e(sel),
        "nonce": crypto.b64e(nonce),
        "aad": aad,
        "ct": crypto.b64e(ct),
    }
    assert crypto.unseal(blob, cle) == clair
    return {"format": 1, "bloc": bloc, "ouvert_par": _porte_de(bloc), "archive": blob}


def _porte_de(bloc: str) -> str:
    return {"T-1": "T-0", "T-8": "T-0", "T-9": "T-0"}[bloc]


def _porte(gid: str, suivant: str, graine: int) -> dict:
    sel = _sel(crypto.SALT_BYTES, graine)
    digest = crypto.derive_key(CLES[gid], sel, ITER)
    cle = {
        "kdf": "pbkdf2-sha256",
        "iter": ITER,
        "salt": crypto.b64e(sel),
        "hash": crypto.b64e(digest),
    }
    assert crypto.key_matches(CLES[gid], cle)
    return {
        "format": 1,
        "porte": gid,
        "titre": f"Porte d'essai {gid}",
        "bloc_suivant": suivant,
        "cle": cle,
    }


def _attendu(archive: bytes, dest: Path) -> None:
    """Ce que fait `core.open_block` après le déchiffrement."""
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        noms = [m.name for m in tar.getmembers()]
        tar.extractall(dest, filter="data")
    for nom in noms:
        if nom.startswith("guides/") and nom.endswith(".html"):
            page = dest / nom
            html, _ = pagebuild.inline_captures(
                page.read_text(encoding="utf-8"), pagebuild.capture_reader(dest)
            )
            page.write_text(html, encoding="utf-8")


def construire(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    gates = out / "racine" / "locked" / "gates"
    gates.mkdir(parents=True)
    for gid, suivant, graine in [("T-0", "T-1", 1), ("T-1", "T-2", 2)]:
        (gates / f"{gid}.json").write_text(
            json.dumps(_porte(gid, suivant, graine)), encoding="utf-8"
        )

    t1 = _tar(sorted(FICHIERS_T1.items()), globaux={"comment": "en-tête global d'essai"})
    lien = tarfile.TarInfo("guides/lien.html")
    lien.type, lien.linkname = tarfile.SYMTYPE, "../../dehors.html"
    t8 = _tar([("guides/T-8.html", b"<p>ok</p>"), lien])
    t9 = _tar([("guides/T-9.html", b"<p>ok</p>"), ("../dehors.txt", b"sortie du dossier")])
    for bloc, archive, graine in [("T-1", t1, 11), ("T-8", t8, 18), ("T-9", t9, 19)]:
        rec = _sceller(archive, CLES["T-0"], bloc, graine)
        (out / "racine" / "locked" / f"{bloc}.enc.json").write_text(
            json.dumps(rec), encoding="utf-8"
        )

    _attendu(t1, out / "attendu" / "T-1")
    lignes = [f"{gid} {cle}" for gid, cle in CLES.items()]
    (out / "cles_essai.txt").write_text(
        "# Clés d'ESSAI des portes T-0 et T-1 (aucun vrai bloc) : porte puis clé\n"
        + "\n".join(lignes)
        + "\n",
        encoding="utf-8",
    )


def _arbre(d: Path) -> dict[str, bytes]:
    return {
        p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()
    }


def main() -> int:
    if "--check" in sys.argv[1:]:
        tmp = ROOT / "build" / "porte_rs_fixtures_check"
        construire(tmp)
        same = _arbre(tmp) == _arbre(OUT)
        shutil.rmtree(tmp)
        print("fixtures porte-rs : " + ("à jour" if same else "PAS à jour (relancer sans --check)"))
        return 0 if same else 1
    construire(OUT)
    print(f"fixtures porte-rs écrites : {len(_arbre(OUT))} fichiers dans {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
