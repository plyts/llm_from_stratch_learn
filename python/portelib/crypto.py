"""Primitives de scellement : PBKDF2-HMAC-SHA256 + AES-256-GCM.

Format compatible WebCrypto (le tag GCM de 16 octets est concaténé au
chiffré, comme le fait `crypto.subtle.encrypt`), pour que le guide HTML
puisse déchiffrer hors ligne avec la même clé.

Ceci est un verrou pédagogique, pas une sécurité forte.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KDF_ITERATIONS = 200_000
SALT_BYTES = 16
NONCE_BYTES = 12


def b64e(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def b64d(s: str) -> bytes:
    return base64.b64decode(s.encode("ascii"))


def derive_key(secret: str, salt: bytes, iterations: int = KDF_ITERATIONS) -> bytes:
    """Clé AES de 32 octets dérivée d'un secret texte (UTF-8)."""
    return hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), salt, iterations, dklen=32)


def seal(plaintext: bytes, secret: str, aad: str = "") -> dict[str, Any]:
    """Chiffre `plaintext` avec une clé dérivée de `secret`. Renvoie un dict JSON-sérialisable."""
    salt = os.urandom(SALT_BYTES)
    nonce = os.urandom(NONCE_BYTES)
    key = derive_key(secret, salt)
    ct = AESGCM(key).encrypt(nonce, plaintext, aad.encode("utf-8") or None)
    return {
        "kdf": "pbkdf2-sha256",
        "iter": KDF_ITERATIONS,
        "salt": b64e(salt),
        "nonce": b64e(nonce),
        "aad": aad,
        "ct": b64e(ct),
    }


def unseal(blob: dict[str, Any], secret: str) -> bytes | None:
    """Déchiffre ; renvoie None si le secret est faux (tag GCM invalide)."""
    key = derive_key(secret, b64d(blob["salt"]), int(blob["iter"]))
    aad = blob.get("aad", "")
    try:
        return AESGCM(key).decrypt(
            b64d(blob["nonce"]), b64d(blob["ct"]), aad.encode("utf-8") or None
        )
    except InvalidTag:
        return None


def key_hash(secret: str, salt: bytes | None = None) -> dict[str, Any]:
    """Hachage salé (PBKDF2) d'une clé, pour vérifier une clé sans la stocker."""
    salt = salt if salt is not None else os.urandom(SALT_BYTES)
    digest = derive_key(secret, salt)
    return {
        "kdf": "pbkdf2-sha256",
        "iter": KDF_ITERATIONS,
        "salt": b64e(salt),
        "hash": b64e(digest),
    }


def key_matches(secret: str, record: dict[str, Any]) -> bool:
    digest = derive_key(secret, b64d(record["salt"]), int(record["iter"]))
    return hmac.compare_digest(digest, b64d(record["hash"]))


def canon(value: Any) -> str:
    """Forme canonique discrète d'une réponse (jamais de flottant brut).

    - tuples -> listes, chaînes -> strip + minuscules, booléens et entiers tels quels ;
    - un flottant lève une erreur : la porte attend des valeurs discrètes.
    """

    def norm(v: Any) -> Any:
        if isinstance(v, bool) or v is None:
            return v
        if isinstance(v, int):
            return int(v)
        if isinstance(v, float):
            raise TypeError("réponse flottante interdite : arrondir/convertir en valeur discrète")
        if isinstance(v, str):
            return " ".join(v.strip().lower().split())
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        if isinstance(v, dict):
            return {str(k): norm(x) for k, x in v.items()}
        # entiers numpy / torch
        if hasattr(v, "item"):
            return norm(v.item())
        raise TypeError(f"type de réponse non pris en charge : {type(v).__name__}")

    return json.dumps(norm(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def normalize_key(text: str) -> str:
    """'Ka Lo-MI ' -> 'ka-lo-mi'."""
    parts = text.strip().lower().replace("_", "-").replace(" ", "-").split("-")
    return "-".join(p for p in parts if p)
