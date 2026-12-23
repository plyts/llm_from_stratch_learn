"""Portes et blocs scellés (section 5 bis).

Vocabulaire
-----------
- porte (gate) : 4 à 8 exercices qui terminent un bloc. Fichier public
  `locked/gates/<BLOC>.json` : énoncés, données, indices, fragments chiffrés,
  hachage salé de la clé. Aucune syllabe en clair.
- fragment : 1 ou 2 syllabes, chiffrées (AES-GCM) avec une clé dérivée de la
  réponse canonique de l'exercice. Bonne réponse = déchiffrement réussi.
- clé du bloc : fragments remis dans l'ordre logique du module, joints par '-'.
- bloc scellé : `locked/<BLOC>.enc.json`, archive tar.gz chiffrée avec la clé
  de la porte précédente.

Règle de discrétion : rien dans ce module n'affiche une syllabe si la variable
d'environnement PORTE_MASQUER vaut 1 (CI, sessions de maintenance).
"""

from __future__ import annotations

import datetime as _dt
import importlib
import importlib.util
import io
import json
import os
import random
import secrets
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

from . import crypto, pagebuild
from .syllabes import tirer

ROOT = Path(__file__).resolve().parents[2]
LOCKED = ROOT / "locked"
GATES_DIR = LOCKED / "gates"
BLOCK_SRC = ROOT / "build" / "blocks"  # sources en clair des blocs, jamais commitées

# Ordre du parcours. (module de porte, module de solutions de référence)
REGISTRY: dict[str, str] = {
    "I-1": "i1",
    "I-2": "i2",
    "I-3": "i3",
    "I-EXAM": "iexam",
    "S1-1": "s1_1",
    "S1-2": "s1_2",
    "S1-3": "s1_3",
    "S1-4": "s1_4",
    "S1-5": "s1_5",
    "S1-6": "s1_6",
    "S1-EXAM": "s1exam",
    "S2-1": "s2_1",
    "S2-2": "s2_2",
    "S2-3": "s2_3",
    "S2-4": "s2_4",
    "S2-5": "s2_5",
    "S2-6": "s2_6",
    "S2-EXAM": "s2exam",
    "S3-1": "s3_1",
    "S3-2": "s3_2",
    "S3-3": "s3_3",
    "S3-4": "s3_4",
    "S3-5": "s3_5",
    "S3-6": "s3_6",
    "S3-7": "s3_7",
    "S3-8": "s3_8",
    "S3-EXAM": "s3exam",
    "S4a-1": "s4a_1",
    "S4a-2": "s4a_2",
    "S4a-3": "s4a_3",
    "S4a-4": "s4a_4",
    "S4a-EXAM": "s4aexam",
    "S4b-1": "s4b_1",
    "S4b-2": "s4b_2",
    "S4-EXAM": "s4exam",
}
NEXT_BLOCK: dict[str, str] = {
    "I-1": "I-2",
    "I-2": "I-3",
    "I-3": "I-EXAM",
    "I-EXAM": "S1-1",
    "S1-1": "S1-2",
    "S1-2": "S1-3",
    "S1-3": "S1-4",
    "S1-4": "S1-5",
    "S1-5": "S1-6",
    "S1-6": "S1-EXAM",
    "S1-EXAM": "S2-1",
    "S2-1": "S2-2",
    "S2-2": "S2-3",
    "S2-3": "S2-4",
    "S2-4": "S2-5",
    "S2-5": "S2-6",
    "S2-6": "S2-EXAM",
    "S2-EXAM": "S3-1",
    "S3-1": "S3-2",
    "S3-2": "S3-3",
    "S3-3": "S3-4",
    "S3-4": "S3-5",
    "S3-5": "S3-6",
    "S3-6": "S3-7",
    "S3-7": "S3-8",
    "S3-8": "S3-EXAM",
    "S3-EXAM": "S4a-1",
    "S4a-1": "S4a-2",
    "S4a-2": "S4a-3",
    "S4a-3": "S4a-4",
    "S4a-4": "S4a-EXAM",
    "S4a-EXAM": "S4b-1",
    "S4b-1": "S4b-2",
    "S4b-2": "S4-EXAM",
    "S4-EXAM": "S5-1",
}

MASK = "■■■"


def masked() -> bool:
    return os.environ.get("PORTE_MASQUER", "0") == "1"


def gate_module(gate_id: str) -> ModuleType:
    return importlib.import_module(f"portelib.gates.{REGISTRY[gate_id]}")


def solutions_module(gate_id: str) -> ModuleType:
    return importlib.import_module(f"portelib.solutions.{REGISTRY[gate_id]}")


def gate_path(gate_id: str) -> Path:
    return GATES_DIR / f"{gate_id}.json"


def block_path(block_id: str) -> Path:
    return LOCKED / f"{block_id}.enc.json"


def load_gate(gate_id: str) -> dict[str, Any]:
    return json.loads(gate_path(gate_id).read_text(encoding="utf-8"))


def fragment_secret(gate_id: str, ex_id: str, answer: Any) -> str:
    return f"{gate_id}|{ex_id}|{crypto.canon(answer)}"


# ---------------------------------------------------------------- construction


def _split_counts(n_ex: int, rng: random.Random) -> list[int]:
    """Nombre de syllabes par fragment : 1 ou 2, total entre max(6, n) et min(10, 2n)."""
    lo, hi = max(6, n_ex), min(10, 2 * n_ex)
    total = rng.randint(lo, hi)
    counts = [1] * n_ex
    for i in rng.sample(range(n_ex), total - n_ex):
        counts[i] = 2
    return counts


def build_gate(gate_id: str) -> dict[str, Any]:
    """Génère une porte neuve (exercices tirés au hasard, clé neuve) et l'écrit.

    Aucune syllabe n'est affichée ni écrite en clair ; l'aléa vient de `secrets`
    (pas de graine conservée).
    """
    gmod, smod = gate_module(gate_id), solutions_module(gate_id)
    rng = random.SystemRandom()
    exercises = gmod.generate(rng)
    if not 4 <= len(exercises) <= 8:
        raise ValueError("une porte compte 4 à 8 exercices")
    gate: dict[str, Any] = {
        "format": 1,
        "porte": gate_id,
        "titre": gmod.TITRE,
        "bloc_suivant": NEXT_BLOCK.get(gate_id),
        "genere_le": _dt.date.today().isoformat(),
        "exercices": exercises,
    }
    answers = smod.reference_answers(gate)
    order: list[str] = smod.ORDER
    if sorted(order) != sorted(e["id"] for e in exercises):
        raise ValueError("ORDER doit contenir chaque exercice une fois")
    counts = _split_counts(len(order), rng)
    pool = tirer(sum(counts))
    fragments: dict[str, str] = {}
    pos = 0
    for ex_id, c in zip(order, counts, strict=True):
        fragments[ex_id] = "-".join(pool[pos : pos + c])
        pos += c
    key = "-".join(pool)
    by_id = {e["id"]: e for e in exercises}
    for ex_id, frag in fragments.items():
        payload = json.dumps({"fragment": frag, "etape": by_id[ex_id]["etape"]}).encode()
        by_id[ex_id]["fragment"] = crypto.seal(
            payload, fragment_secret(gate_id, ex_id, answers[ex_id]), aad=f"{gate_id}/{ex_id}"
        )
    gate["cle"] = crypto.key_hash(key)
    del key, pool, fragments  # le secret ne survit qu'en mémoire, le temps du scellement
    GATES_DIR.mkdir(parents=True, exist_ok=True)
    gate_path(gate_id).write_text(json.dumps(gate, indent=1, ensure_ascii=False), encoding="utf-8")
    return gate


# ------------------------------------------------------------------- vérification


def try_fragment(gate: dict[str, Any], ex: dict[str, Any], answer: Any) -> dict[str, str] | None:
    try:
        secret = fragment_secret(gate["porte"], ex["id"], answer)
    except TypeError:
        return None
    raw = crypto.unseal(ex["fragment"], secret)
    return None if raw is None else json.loads(raw)


def reference_key(gate_id: str) -> str:
    """Reconstitue la clé d'une porte avec les solutions de référence (en mémoire)."""
    gate = load_gate(gate_id)
    smod = solutions_module(gate_id)
    answers = smod.reference_answers(gate)
    by_id = {e["id"]: e for e in gate["exercices"]}
    parts = []
    for ex_id in smod.ORDER:
        frag = try_fragment(gate, by_id[ex_id], answers[ex_id])
        if frag is None:
            raise RuntimeError(f"porte {gate_id} : la référence n'ouvre pas {ex_id}")
        parts.append(frag["fragment"])
    key = "-".join(parts)
    if not crypto.key_matches(key, gate["cle"]):
        raise RuntimeError(f"porte {gate_id} : clé assemblée invalide")
    return key


def mutate(answer: Any) -> Any:
    """Une mauvaise réponse plausible (pour vérifier qu'elle échoue)."""
    if isinstance(answer, bool):
        return not answer
    if isinstance(answer, int):
        return answer + 1
    if isinstance(answer, str):
        return answer + "x"
    if isinstance(answer, (list, tuple)):
        if not answer:
            return [0]
        return [mutate(answer[0]), *list(answer[1:])]
    if isinstance(answer, dict):
        k = sorted(answer)[0]
        return {**answer, k: mutate(answer[k])}
    raise TypeError(type(answer))


# ------------------------------------------------------------------ blocs scellés


def _tar_dir(src: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as tar:
        for p in sorted(src.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                info = tar.gettarinfo(str(p), arcname=p.relative_to(src).as_posix())
                info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
                with p.open("rb") as fh:
                    tar.addfile(info, fh)
    return buf.getvalue()


def seal_block(block_id: str, opened_by: str, src: Path | None = None) -> Path:
    """Scelle `build/blocks/<bloc>/` avec la clé de la porte `opened_by`."""
    src = src or BLOCK_SRC / block_id
    if not src.is_dir():
        raise FileNotFoundError(src)
    key = reference_key(opened_by)
    blob = crypto.seal(_tar_dir(src), key, aad=f"bloc/{block_id}")
    del key
    out = {"format": 1, "bloc": block_id, "ouvert_par": opened_by, "archive": blob}
    block_path(block_id).write_text(json.dumps(out), encoding="utf-8")
    return block_path(block_id)


def open_block(block_id: str, key: str, dest: Path | None = None) -> list[str]:
    """Vérifie la clé et extrait le bloc dans `dest` (racine du dépôt par défaut)."""
    rec = json.loads(block_path(block_id).read_text(encoding="utf-8"))
    gate = load_gate(rec["ouvert_par"])
    key = crypto.normalize_key(key)
    if not crypto.key_matches(key, gate["cle"]):
        raise PermissionError("clé incorrecte")
    raw = crypto.unseal(rec["archive"], key)
    if raw is None:
        raise PermissionError("archive illisible avec cette clé")
    dest = (dest or ROOT).resolve()
    names = []
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        for m in tar.getmembers():
            target = (dest / m.name).resolve()
            if not m.isfile() or dest not in target.parents:
                raise ValueError(f"entrée d'archive refusée : {m.name}")
            names.append(m.name)
        tar.extractall(dest, filter="data")
    # Guide autonome : ses captures (extraites à côté) intégrées dans la page, qui s'affiche
    # alors complète même ouverte seule (téléchargée, visualiseur, autre dossier).
    for name in names:
        if name.startswith("guides/") and name.endswith(".html"):
            page = dest / name
            html, _ = pagebuild.inline_captures(
                page.read_text(encoding="utf-8"), pagebuild.capture_reader(dest)
            )
            page.write_text(html, encoding="utf-8")
    return names


# ------------------------------------------------------------- code de l'élève


def load_student_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # @dataclass cherche le module dans sys.modules
    spec.loader.exec_module(mod)
    return mod


def safe_call(fn: Callable[[], Any]) -> Any:
    """Appelle fn ; une exception (dont NotImplementedError) devient None (= pas de fragment)."""
    try:
        return fn()
    except Exception:  # noqa: BLE001 - le code de l'élève peut lever n'importe quoi
        return None


def jeton_tuteur(gate_id: str, ex_id: str, sel: str) -> str:
    """Jeton remis par le tuteur quand l'explication obtient au moins la note minimale.

    Verrou d'honneur : quiconque lit ce code peut le recalculer (documenté).
    """
    import base64
    import hashlib

    digest = hashlib.sha256(f"tuteur|{gate_id}|{ex_id}|{sel}".encode()).digest()
    return base64.b32encode(digest).decode("ascii").lower()[:10]


def toml_value(v: Any) -> str:
    """Valeur Python -> littéral TOML (réponses de référence écrites pour les démonstrations)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    return str(v)


def floor_milli(x: float) -> int:
    """floor(1000 x) : valeur discrète tirée d'un flottant (la génération évite les bords)."""
    import math

    return math.floor(x * 1000)


def far_from_edge(x: float, margin: float = 0.02) -> bool:
    """Vrai si 1000 x est à plus de `margin` d'un entier (floor stable malgré le bruit 1e-5)."""
    f = (x * 1000) % 1.0
    return margin < f < 1 - margin


def new_salt() -> str:
    return secrets.token_hex(8)
