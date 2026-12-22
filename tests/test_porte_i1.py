"""Porte I-1 : la référence ouvre tout, une mauvaise réponse n'ouvre rien."""

import textwrap

import pytest
from portelib import core
from portelib.solutions import i1 as sol


@pytest.fixture(scope="module")
def gate():
    return core.load_gate("I-1")


def test_gate_shape(gate):
    assert gate["porte"] == "I-1"
    assert 4 <= len(gate["exercices"]) <= 8
    types = {e["type"] for e in gate["exercices"]}
    assert {"code", "bug", "calcul", "ordre", "expliquer", "anki"} <= types
    for e in gate["exercices"]:
        assert set(e["fragment"]) == {"kdf", "iter", "salt", "nonce", "aad", "ct"}
        assert len(e["indices"]) >= 2


def test_reference_opens_every_fragment(gate):
    ref = sol.reference_answers(gate)
    for e in gate["exercices"]:
        assert core.try_fragment(gate, e, ref[e["id"]]) is not None, e["id"]


def test_reference_key_matches(gate):
    key = core.reference_key("I-1")
    n = len(key.split("-"))
    assert 6 <= n <= 10


def test_wrong_answers_fail(gate):
    ref = sol.reference_answers(gate)
    for e in gate["exercices"]:
        assert core.try_fragment(gate, e, core.mutate(ref[e["id"]])) is None, e["id"]


def test_bug_is_real(gate):
    """Le code bogué de E4 donne une sortie différente de la référence."""
    ex = {e["id"]: e for e in gate["exercices"]}["E4"]
    ns = {}
    exec(ex["donnees"]["code_bogue"], ns)
    cases = ex["donnees"]["entrees"]
    assert [ns["batch_max"](*c) for c in cases] != [sol.batch_max(*c) for c in cases]


def test_parse_version_reference():
    assert sol.parse_version("rustc 1.97.0 (2d8144b78 2026-07-07)") == (1, 97, 0)
    assert sol.parse_version("2.15.0+cu132") == (2, 15, 0)
    assert sol.parse_version("git version 2.43.0.windows.1") == (2, 43, 0)
    assert sol.parse_version("NVIDIA driver 580.42") == (580, 42, 0)


def test_tensor_bytes_reference():
    import torch

    t = torch.empty(50257, 768, dtype=torch.bfloat16)
    assert sol.tensor_bytes([50257, 768], "bfloat16") == t.numel() * t.element_size()


def _write_student(tmp_path, gate, *, fix_bug=True):
    """Simule un élève qui a tout réussi (code + reponses.toml)."""
    ex = {e["id"]: e for e in gate["exercices"]}
    ref = sol.reference_answers(gate)
    batch_src = (
        textwrap.dedent(
            """
        def batch_max(libre_mio, reserve_mio, octets_par_exemple):
            dispo = (libre_mio - reserve_mio) * 1024 * 1024
            if dispo < octets_par_exemple:
                return 0
            b = 1
            while b * 2 * octets_par_exemple <= dispo:
                b *= 2
            return b
        """
        )
        if fix_bug
        else ex["E4"]["donnees"]["code_bogue"]
    )
    (tmp_path / "porte_i1.py").write_text(
        "from portelib.solutions.i1 import parse_version, tensor_bytes\n" + batch_src,
        encoding="utf-8",
    )

    def toml(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return f'"{v}"'
        if isinstance(v, list):
            return "[" + ", ".join(toml(x) for x in v) + "]"
        return str(v)

    (tmp_path / "reponses.toml").write_text(
        "\n".join(f"{k} = {toml(ref[k])}" for k in ("E3", "E5", "E6", "E7")), encoding="utf-8"
    )


def test_student_full_success(tmp_path, gate, monkeypatch, capsys):

    import importlib

    cli = importlib.import_module("porte_cli")
    monkeypatch.setattr(cli, "STATE", tmp_path / "state.json")
    _write_student(tmp_path, gate)
    rc = cli.main(["check", "I-1", "--dossier", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "7/7" in out
    assert core.MASK in out
    key = core.reference_key("I-1")
    assert key not in out
    for frag in key.split("-"):
        assert f"] {frag}\n" not in out  # masqué


def test_student_buggy_code_fails_e4(tmp_path, gate, monkeypatch, capsys):
    import importlib

    cli = importlib.import_module("porte_cli")
    monkeypatch.setattr(cli, "STATE", tmp_path / "state.json")
    _write_student(tmp_path, gate, fix_bug=False)
    rc = cli.main(["check", "I-1", "--dossier", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "ERROR E4" in out and "6/7" in out


def test_hint_unlocks_after_three_failures(tmp_path, gate, monkeypatch, capsys):
    import importlib

    cli = importlib.import_module("porte_cli")
    monkeypatch.setattr(cli, "STATE", tmp_path / "state.json")
    (tmp_path / "reponses.toml").write_text('E5 = "ABCDEFGH"\n', encoding="utf-8")
    ref = sol.reference_answers(gate)
    if ref["E5"] == "abcdefgh":  # tirage improbable : on choisit une autre mauvaise réponse
        (tmp_path / "reponses.toml").write_text('E5 = "HGFEDCBA"\n', encoding="utf-8")
    for _ in range(3):
        cli.main(["check", "I-1", "--dossier", str(tmp_path)])
    out = capsys.readouterr().out
    assert "nouvel indice débloqué" in out


def test_tutor_token_requires_16(capsys):
    import importlib

    cli = importlib.import_module("porte_cli")
    assert cli.main(["tuteur-jeton", "I-1", "E6", "--note", "15.5"]) == 1
    assert cli.main(["tuteur-jeton", "I-1", "E6", "--note", "16"]) == 0


def test_block_seal_open_roundtrip(tmp_path, monkeypatch):
    src = tmp_path / "src"
    (src / "guides").mkdir(parents=True)
    (src / "guides" / "X.html").write_text("<p>bloc</p>", encoding="utf-8")
    monkeypatch.setattr(core, "LOCKED", tmp_path / "locked")
    monkeypatch.setattr(core, "GATES_DIR", core.ROOT / "locked" / "gates")
    (tmp_path / "locked").mkdir()
    monkeypatch.setattr(core, "block_path", lambda b: tmp_path / "locked" / f"{b}.enc.json")
    core.seal_block("I-2", "I-1", src=src)
    key = core.reference_key("I-1")
    dest = tmp_path / "out"
    dest.mkdir()
    assert core.open_block("I-2", key, dest) == ["guides/X.html"]
    assert (dest / "guides" / "X.html").read_text(encoding="utf-8") == "<p>bloc</p>"
    with pytest.raises(PermissionError):
        core.open_block("I-2", key + "-x", dest)


def test_ouverture_integre_les_captures_dans_le_guide(tmp_path, monkeypatch):
    """Le guide installé est autonome : ses captures deviennent des URL data: (mêmes octets)."""
    import base64

    src = tmp_path / "src"
    (src / "guides").mkdir(parents=True)
    (src / "captures" / "ui").mkdir(parents=True)
    png = b"\x89PNG\r\n\x1a\n" + bytes(range(40))
    (src / "captures" / "CAP-X.png").write_bytes(png)
    (src / "captures" / "ui" / "CAP-Y.png").write_bytes(png[::-1])
    (src / "guides" / "X.html").write_text(
        '<img src="../captures/CAP-X.png" alt="x"><img src="../captures/ui/CAP-Y.png" alt="y">'
        '<img src="../captures/ABSENTE.png" alt="z"><a href="../captures/raw/CAP-X.txt">brut</a>',
        encoding="utf-8",
    )
    monkeypatch.setattr(core, "block_path", lambda b: tmp_path / f"{b}.enc.json")
    core.seal_block("I-2", "I-1", src=src)
    dest = tmp_path / "out"
    dest.mkdir()
    names = core.open_block("I-2", core.reference_key("I-1"), dest)
    assert sorted(names) == ["captures/CAP-X.png", "captures/ui/CAP-Y.png", "guides/X.html"]
    page = (dest / "guides" / "X.html").read_text(encoding="utf-8")
    b64 = base64.b64encode(png).decode()
    assert f'src="data:image/png;base64,{b64}" data-capture="captures/CAP-X.png"' in page
    assert 'data-capture="captures/ui/CAP-Y.png"' in page
    assert 'src="../captures/ABSENTE.png"' in page  # absente : laissée telle quelle
    assert 'href="../captures/raw/CAP-X.txt"' in page  # les liens ne changent pas
    assert (dest / "captures" / "CAP-X.png").read_bytes() == png  # le fichier reste aussi


def test_inline_captures_idempotent_et_refuse_les_chemins_sortants(tmp_path):
    from portelib import pagebuild

    (tmp_path / "captures").mkdir()
    (tmp_path / "captures" / "A.png").write_bytes(b"abc")
    (tmp_path / "secret.png").write_bytes(b"non")
    read = pagebuild.capture_reader(tmp_path)
    page = '<img src="../captures/A.png"><img src="../captures/../secret.png"><img src="../captures/A.txt">'
    once, missing = pagebuild.inline_captures(page, read)
    assert 'src="data:image/png;base64,YWJj" data-capture="captures/A.png"' in once
    assert 'src="../captures/../secret.png"' in once  # « .. » : jamais lu, laissé tel quel
    assert "bm9u" not in once  # base64 de « non »
    assert missing == ["captures/A.txt"]  # pas une image
    assert pagebuild.inline_captures(once, read)[0] == once
