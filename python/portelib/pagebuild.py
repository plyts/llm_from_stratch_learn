"""Rend chaque page de guide autonome : CSS, JS et captures intégrés dans le HTML.

Une page ouverte seule (téléchargée, visualiseur de fichiers, aperçu `blob:` d'un bloc déchiffré)
ne peut pas charger `assets/style.css` ni `../captures/X.png` par un chemin relatif : sans
intégration, elle s'affiche sans style et sans images. Les captures deviennent des URL `data:`
(octets du fichier en base64, inchangés). Les blocs chiffrés (`assets/locked/<bloc>.js`, plusieurs
Mo chacun) restent externes : app.js charge celui dont la clé vient d'être vérifiée, depuis le
dossier guides/.

Les opérations sont idempotentes : un bloc déjà intégré est remplacé par la version courante, une
image déjà intégrée n'est plus touchée.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Callable
from pathlib import Path

INLINE_CSS = ("style.css",)
INLINE_JS = ("parcours.js", "gates-data.js", "app.js", "portal.js")

_CSS_RE = re.compile(
    r'<link rel="stylesheet" href="assets/(?P<n1>[\w.-]+)">'
    r'|<style data-inline="assets/(?P<n2>[\w.-]+)">.*?</style>',
    re.S,
)
_JS_RE = re.compile(
    r'<script src="assets/(?P<n1>[\w.-]+)"></script>'
    r'|<script data-inline="assets/(?P<n2>[\w.-]+)">.*?</script>',
    re.S,
)


def _script_safe(js: str) -> str:
    # « </ » fermerait la balise <script> : « <\/ » est équivalent dans une chaîne JS.
    return js.replace("</", "<\\/")


def inline_assets(page: str, assets: Path, override: dict[str, str] | None = None) -> str:
    """`override` : contenus d'assets fraîchement générés (nom -> texte), prioritaires sur le disque."""
    override = override or {}

    def read(name: str) -> str:
        return override[name] if name in override else (assets / name).read_text(encoding="utf-8")

    def css(m: re.Match) -> str:
        name = m.group("n1") or m.group("n2")
        if name not in INLINE_CSS:
            return m.group(0)
        body = read(name)
        return f'<style data-inline="assets/{name}">\n{body}</style>'

    def js(m: re.Match) -> str:
        name = m.group("n1") or m.group("n2")
        if name not in INLINE_JS:
            return m.group(0)
        body = _script_safe(read(name))
        return f'<script data-inline="assets/{name}">\n{body}</script>'

    return _JS_RE.sub(js, _CSS_RE.sub(css, page))


IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
}
# src="../captures/…" : le chemin des captures vu depuis guides/ ; « .. » refusé dans la suite
_IMG_RE = re.compile(r'src="\.\./(captures/(?:[\w-]+/)*[\w.-]+)"')


def inline_captures(page: str, read: Callable[[str], bytes | None]) -> tuple[str, list[str]]:
    """Remplace chaque `src="../captures/X"` par une URL `data:` ; `read("captures/X")` rend les
    octets, ou None si le fichier manque (la référence reste alors telle quelle).

    Rend la page et la liste des captures introuvables. L'attribut `data-capture` garde le chemin
    d'origine (traçabilité, et tests qui comparent les octets intégrés au fichier).
    """
    missing: list[str] = []

    def sub(m: re.Match) -> str:
        rel = m.group(1)
        mime = IMAGE_MIME.get(Path(rel).suffix.lower())
        data = read(rel) if mime and ".." not in rel.split("/") else None
        if data is None:
            missing.append(rel)
            return m.group(0)
        b64 = base64.b64encode(data).decode("ascii")
        return f'src="data:{mime};base64,{b64}" data-capture="{rel}"'

    return _IMG_RE.sub(sub, page), missing


def capture_reader(root: Path) -> Callable[[str], bytes | None]:
    """Lit `root/captures/...` ; None si absent ou hors de `root` (lien symbolique, « .. »)."""
    root = root.resolve()

    def read(rel: str) -> bytes | None:
        p = (root / rel).resolve()
        if root not in p.parents or not p.is_file():
            return None
        return p.read_bytes()

    return read
