"""Rend chaque page de guide autonome : CSS et JS intégrés dans le HTML.

Une page ouverte seule (téléchargée, visualiseur de fichiers, aperçu `blob:` d'un bloc déchiffré)
ne peut pas charger `assets/style.css` par un chemin relatif : sans intégration, elle s'affiche
sans style. Les blocs chiffrés (`assets/locked/<bloc>.js`, plusieurs Mo chacun) restent
externes : app.js charge celui dont la clé vient d'être vérifiée, depuis le dossier guides/.

L'opération est idempotente : un bloc déjà intégré est remplacé par la version courante.
"""

from __future__ import annotations

import re
from pathlib import Path

INLINE_CSS = ("style.css",)
INLINE_JS = ("parcours.js", "gates-data.js", "app.js")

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
