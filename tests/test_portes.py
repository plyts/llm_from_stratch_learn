"""Toutes les portes du registre : la référence ouvre tout, une mauvaise réponse n'ouvre rien,
la clé n'apparaît pas en clair, et chaque bloc scellé s'ouvre avec la clé de sa porte."""

import pytest
from portelib import core


@pytest.mark.parametrize("gate_id", list(core.REGISTRY))
def test_gate(gate_id, tmp_path):
    gate = core.load_gate(gate_id)
    smod = core.solutions_module(gate_id)
    ref = smod.reference_answers(gate)
    assert 4 <= len(gate["exercices"]) <= 8
    for ex in gate["exercices"]:
        assert core.try_fragment(gate, ex, ref[ex["id"]]) is not None, ex["id"]
        assert core.try_fragment(gate, ex, core.mutate(ref[ex["id"]])) is None, ex["id"]
    key = core.reference_key(gate_id)
    assert 6 <= len(key.split("-")) <= 10
    assert key not in core.gate_path(gate_id).read_text(encoding="utf-8")
    nxt = core.NEXT_BLOCK[gate_id]
    if core.block_path(nxt).exists():
        names = core.open_block(nxt, key, tmp_path)
        assert f"guides/{nxt}.html" in names


@pytest.mark.parametrize("gate_id", list(core.REGISTRY))
def test_reference_student_passes_check(gate_id, tmp_path, monkeypatch, capsys):
    import importlib

    cli = importlib.import_module("porte_cli")
    monkeypatch.setattr(cli, "STATE", tmp_path / "state.json")
    d = tmp_path / "eleve"
    d.mkdir()
    core.solutions_module(gate_id).write_reference_student(core.load_gate(gate_id), d)
    assert cli.main(["check", gate_id, "--dossier", str(d)]) == 0
    out = capsys.readouterr().out
    assert core.MASK in out and core.reference_key(gate_id) not in out


def test_i2_bug_is_real():
    from portelib.gates import i2 as g

    gate = core.load_gate("I-2")
    d = {e["id"]: e for e in gate["exercices"]}["E4"]["donnees"]
    X, y, sondes = g.train_data(d)
    good = g._exec_fn(g.TRAIN_CORRECT, "entrainer_et_predire")(
        X, y, sondes, d["steps"], d["lr"], d["seed"]
    )
    bad = core.safe_call(
        lambda: g._exec_fn(d["code_bogue"], "entrainer_et_predire")(
            X, y, sondes, d["steps"], d["lr"], d["seed"]
        )
    )
    assert bad is None or list(bad) != list(good)
