"""Copie de secours : la clé d'un scénario, chiffrée avec la phrase de l'élève (tout en mémoire)."""

import io
import json
from types import SimpleNamespace

import pytest
from portelib import core


@pytest.fixture
def cli(tmp_path, monkeypatch):
    import porte_cli

    (tmp_path / "progress").mkdir()
    monkeypatch.setattr(porte_cli, "ROOT", tmp_path)
    monkeypatch.setattr(porte_cli, "SECOURS", tmp_path / "secours")
    return porte_cli


PHRASE = "une phrase de test assez longue"


def _ecrire(cli, cle, phrase=PHRASE, again=None, remplacer=False):
    entree = io.StringIO(f"{cle}\n{phrase}\n{again or phrase}\n")
    return cli.cmd_secours_ecrire(
        SimpleNamespace(scenario="install", cle_stdin=entree, remplacer=remplacer)
    )


def _lire(cli, phrase):
    return cli.cmd_secours_lire(
        SimpleNamespace(scenario="install", cle_stdin=io.StringIO(phrase + "\n"))
    )


def test_aller_retour_masque(cli, tmp_path, capsys):
    key = core.reference_key("I-EXAM")
    assert _ecrire(cli, key) == 0
    rec = (tmp_path / "secours" / "install.enc.json").read_text(encoding="utf-8")
    assert key not in rec and PHRASE not in rec
    capsys.readouterr()
    assert _lire(cli, PHRASE) == 0
    out = capsys.readouterr().out
    assert core.MASK in out and key not in out
    log = json.loads((tmp_path / "progress" / "secours_usage.json").read_text(encoding="utf-8"))
    assert [e["action"] for e in log] == ["ecrire", "lire"]
    assert key not in json.dumps(log)


def test_mauvaise_phrase_et_mauvaise_cle(cli, tmp_path):
    key = core.reference_key("I-EXAM")
    assert _ecrire(cli, key + "-faux") == 1
    assert not (tmp_path / "secours" / "install.enc.json").exists()
    assert _ecrire(cli, key, again="autre phrase de test longue") == 1
    assert _ecrire(cli, key, phrase="courte", again="courte") == 1
    assert _ecrire(cli, key) == 0
    assert _ecrire(cli, key) == 2  # pas d'écrasement silencieux
    assert _lire(cli, "mauvaise phrase de secours") == 1
