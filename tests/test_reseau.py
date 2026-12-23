"""scripts/reseau.py : ouverture HTTP des téléchargeurs, avec nouvelles tentatives (HTTP 429, 5xx,
réseau coupé), sans jamais réessayer une erreur définitive (404, 403)."""

import email.message
import io
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import reseau  # noqa: E402


def erreur(
    code: int, retry_after: str | None = None, ratelimit: str | None = None
) -> urllib.error.HTTPError:
    h = email.message.Message()
    if retry_after is not None:
        h["Retry-After"] = retry_after
    if ratelimit is not None:
        h["RateLimit"] = ratelimit
    return urllib.error.HTTPError("https://exemple.invalid/f", code, "x", h, io.BytesIO(b""))


def faux_urlopen(monkeypatch, issues):
    """Chaque appel consomme une issue : une exception à lever ou une réponse à rendre."""
    appels = []

    def urlopen(req, timeout=None):
        appels.append(timeout)
        issue = issues.pop(0)
        if isinstance(issue, BaseException):
            raise issue
        return issue

    monkeypatch.setattr(reseau.urllib.request, "urlopen", urlopen)
    return appels


def test_429_puis_succes_attend_le_retry_after(monkeypatch):
    appels = faux_urlopen(monkeypatch, [erreur(429, "7"), erreur(429), "réponse"])
    pauses = []
    assert reseau.ouvrir("u", timeout=33, dormir=pauses.append) == "réponse"
    assert appels == [33, 33, 33]
    assert pauses[0] == 7  # Retry-After du serveur
    assert pauses[1] == reseau.ATTENTE * 2  # sinon attente doublée à chaque essai


def test_429_de_hugging_face_attend_la_fin_de_la_fenetre(monkeypatch):
    # en-tête de Hugging Face : t = secondes avant la nouvelle fenêtre de 300 s
    faux_urlopen(monkeypatch, [erreur(429, ratelimit='"resolvers";r=0;t=185'), "ok"])
    pauses = []
    assert reseau.ouvrir("u", dormir=pauses.append) == "ok"
    assert pauses == [186]  # une seconde de plus que t


def test_erreurs_serveur_et_reseau_reessayees(monkeypatch):
    issues = [erreur(503), urllib.error.URLError("coupé"), TimeoutError(), "ok"]
    faux_urlopen(monkeypatch, issues)
    assert reseau.ouvrir("u", dormir=lambda s: None) == "ok"


@pytest.mark.parametrize("code", [403, 404])
def test_erreur_definitive_jamais_reessayee(monkeypatch, code):
    appels = faux_urlopen(monkeypatch, [erreur(code), "jamais lu"])
    with pytest.raises(urllib.error.HTTPError):
        reseau.ouvrir("u", dormir=lambda s: None)
    assert len(appels) == 1


def test_abandon_apres_le_dernier_essai(monkeypatch):
    appels = faux_urlopen(monkeypatch, [erreur(429)] * 3)
    pauses = []
    with pytest.raises(urllib.error.HTTPError):
        reseau.ouvrir("u", essais=3, dormir=pauses.append)
    assert len(appels) == 3 and len(pauses) == 2


def test_attente_plafonnee(monkeypatch):
    faux_urlopen(monkeypatch, [erreur(429, "86400"), "ok"])
    pauses = []
    reseau.ouvrir("u", dormir=pauses.append)
    assert pauses == [reseau.PLAFOND]


def test_chaque_telechargeur_passe_par_reseau():
    for p in sorted((ROOT / "scripts").glob("telecharger_*.py")):
        texte = p.read_text(encoding="utf-8")
        assert "urllib.request.urlopen" not in texte, p.name
        assert "reseau.ouvrir(" in texte, p.name
