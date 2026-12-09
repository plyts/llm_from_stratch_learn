"""S2-6 Option Colab ou Kaggle : entraîner sur un GPU distant sans rien perdre.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S2-6

Oracles indépendants de notre code :
  - le tenseur doré golden/S2-6 : la trajectoire d'un entraînement NON interrompu, calculée par une
    boucle PyTorch simple (8 pas d'AdamW) ;
  - le même entraînement sans coupure, comparé bit à bit à l'entraînement coupé puis repris ;
  - des secrets factices construits à l'exécution (aucun n'est écrit tel quel dans ce fichier).
Aucun test n'a besoin d'un GPU, sauf celui marqué « gpu ».
"""

import json
import platform
import random
from pathlib import Path

import pytest
import torch
from portelib.impl import load
from safetensors.torch import load_file

c = load("s2.s2_6_distant")
ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "golden" / "S2-6" / "reprise.safetensors"


# ------------------------------------------------------------------ outils des tests


def tiny(seed: int, dropout: float = 0.0, V: int = 7, C: int = 4) -> torch.nn.Module:
    torch.manual_seed(seed)
    layers = [torch.nn.Embedding(V, C)]
    if dropout:
        layers.append(torch.nn.Dropout(dropout))
    layers.append(torch.nn.Linear(C, V))
    return torch.nn.Sequential(*layers)


def batches(seed: int, n: int, V: int = 7, B: int = 2, T: int = 3):
    g = torch.Generator().manual_seed(seed)
    xs = torch.randint(0, V, (n, B, T), generator=g)
    ys = torch.randint(0, V, (n, B, T), generator=g)
    return lambda step: (xs[step], ys[step])


class Crash(Exception):
    pass


def crashing(batch_fn, at: int):
    def fn(step):
        if step == at:
            raise Crash(f"coupure simulée au pas {at}")
        return batch_fn(step)

    return fn


def same_params(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    return all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


# ------------------------------------------------------------------ 4.1 matériel


def test_rapport_d_environnement():
    r = c.environment_report()
    assert set(r) == {"python", "torch", "platform", "cpu_count", "cuda", "gpu", "vram_gib", "bf16"}
    assert r["python"] == platform.python_version()
    assert r["torch"] == torch.__version__
    assert r["cuda"] == torch.cuda.is_available()
    assert isinstance(r["cpu_count"], int) and r["cpu_count"] >= 1
    if not r["cuda"]:
        assert r["gpu"] is None and r["vram_gib"] is None and r["bf16"] is None
    json.dumps(r)  # sérialisable : il finit dans un fichier de résultats


def test_choix_du_device():
    assert c.pick_device("cpu") == "cpu"
    assert c.pick_device("auto") == ("cuda" if torch.cuda.is_available() else "cpu")
    assert c.pick_device() == c.pick_device("auto")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            c.pick_device("cuda")  # demander un GPU absent est une erreur claire, pas un repli muet
    with pytest.raises(ValueError):
        c.pick_device("tpu")


# ------------------------------------------------------------------ 4.2 mémoire


def test_budget_memoire():
    b = c.memory_budget(124_439_808, vram_gib=6.0)  # GPT-2 124M, entraînement complet, float32
    assert b["weights"] == 124_439_808 * 4
    assert b["grads"] == 124_439_808 * 4
    assert b["adam"] == 124_439_808 * 8  # deux moments
    assert b["total"] == 124_439_808 * 16
    assert b["fits"] is True
    small = c.memory_budget(1_000_000, vram_gib=0.01, trainable=250_000)
    assert small["grads"] == 1_000_000 and small["adam"] == 2_000_000  # seuls les entraînables
    assert small["total"] == 7_000_000 and small["fits"] is True  # 0,01 Gio = 10 737 418 octets
    assert c.memory_budget(1_000_000, vram_gib=0.01)["fits"] is False  # 16 000 000 > 10 737 418
    assert c.memory_budget(500_000, vram_gib=0.01)["fits"] is True  # 8 000 000 octets
    # Gio et non Go : 65 M paramètres = 1 040 000 000 octets, plus que 10⁹ mais moins que 2³⁰
    edge = c.memory_budget(65_000_000, vram_gib=1.0)
    assert edge["total"] == 1_040_000_000 and edge["fits"] is True
    assert edge["total_gib"] == pytest.approx(1_040_000_000 / 2**30)


# ------------------------------------------------------------------ 4.3 point de contrôle


def test_point_de_controle_aller_retour(tmp_path):
    m = tiny(0)
    opt = torch.optim.AdamW(m.parameters(), lr=0.05)
    fn = batches(1, 3)
    for s in range(3):  # quelques pas, pour que l'optimiseur ait un état
        x, y = fn(s)
        loss = torch.nn.functional.cross_entropy(m(x).reshape(-1, 7), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    random.seed(11)
    torch.manual_seed(12)
    path = tmp_path / "sous" / "dossier" / "ckpt.pt"  # dossiers absents : créés
    c.save_checkpoint(path, m, opt, step=3, extra={"losses": [1.0, 2.0]})
    assert path.exists() and [p.name for p in path.parent.iterdir()] == ["ckpt.pt"]  # rien d'autre
    expect_py, expect_t = random.random(), torch.rand(3)

    m2 = tiny(99)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=0.05)
    random.seed(0)
    torch.manual_seed(0)
    info = c.load_checkpoint(path, m2, opt2)
    assert info == {"step": 3, "extra": {"losses": [1.0, 2.0]}}
    assert same_params(m, m2)
    s1, s2 = opt.state_dict()["state"], opt2.state_dict()["state"]
    assert all(torch.equal(s1[k]["exp_avg_sq"], s2[k]["exp_avg_sq"]) for k in s1)
    assert random.random() == expect_py  # les générateurs aléatoires repartent du même point
    assert torch.equal(torch.rand(3), expect_t)
    m3 = tiny(5)
    assert c.load_checkpoint(path, m3)["step"] == 3 and same_params(m, m3)  # sans optimiseur


def test_point_de_controle_ecriture_atomique(tmp_path, monkeypatch):
    m = tiny(0)
    opt = torch.optim.AdamW(m.parameters(), lr=0.05)
    path = tmp_path / "ckpt.pt"
    c.save_checkpoint(path, m, opt, step=7)
    real_save = torch.save

    def coupure(obj, f, *a, **k):  # la machine s'éteint au milieu de l'écriture
        Path(f).write_bytes(b"debut de fichier tronque")
        raise OSError("disque plein")

    monkeypatch.setattr(torch, "save", coupure)
    with pytest.raises(OSError):
        c.save_checkpoint(path, tiny(3), opt, step=8)
    monkeypatch.setattr(torch, "save", real_save)
    assert c.load_checkpoint(path, tiny(4))["step"] == 7  # l'ancien point de contrôle est intact


def test_point_de_controle_format_inconnu(tmp_path):
    path = tmp_path / "autre.pt"
    torch.save({"model": {}}, path)
    with pytest.raises(ValueError):
        c.load_checkpoint(path, tiny(0))


# ------------------------------------------------------------------ 4.4 reprise


def _golden_model(g):
    m = torch.nn.Sequential(torch.nn.Embedding(7, 4), torch.nn.Linear(4, 7))
    with torch.no_grad():
        m[0].weight.copy_(g["wte"])
        m[1].weight.copy_(g["W"])
        m[1].bias.copy_(g["b"])
    return m


def test_tenseur_dore_entrainement_sans_coupure(tmp_path):
    g = load_file(GOLD)
    lr, wd = (float(v) for v in g["hyper"])
    m = _golden_model(g)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    res = c.train_resumable(
        m, opt, lambda s: (g["x"][s], g["targets"][s]), 8, tmp_path / "ck.pt", ckpt_every=3
    )
    assert res["step"] == 8 and res["stopped"] == "fin" and res["resumed_from"] == 0
    assert torch.allclose(torch.tensor(res["losses"]), g["losses"], atol=1e-5)
    assert (m[0].weight - g["final_wte"]).abs().max() <= 1e-5
    assert (m[1].weight - g["final_W"]).abs().max() <= 1e-5
    assert (m[1].bias - g["final_b"]).abs().max() <= 1e-5


def test_tenseur_dore_coupure_puis_reprise(tmp_path):
    g = load_file(GOLD)
    lr, wd = (float(v) for v in g["hyper"])
    path = tmp_path / "ck.pt"
    fn = lambda s: (g["x"][s], g["targets"][s])  # noqa: E731
    m = _golden_model(g)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    with pytest.raises(Crash):
        c.train_resumable(m, opt, crashing(fn, 5), 8, path, ckpt_every=2)
    m2 = tiny(123)  # nouvelle session : poids quelconques, optimiseur neuf
    opt2 = torch.optim.AdamW(m2.parameters(), lr=lr, weight_decay=wd)
    res = c.train_resumable(m2, opt2, fn, 8, path, ckpt_every=2)
    assert res["resumed_from"] == 4  # dernier point de contrôle avant la coupure au pas 5
    assert (
        res["step"] == 8 and len(res["losses"]) == 8
    )  # historique complet, pas seulement 4 pertes
    assert torch.allclose(torch.tensor(res["losses"]), g["losses"], atol=1e-5)
    assert (m2[0].weight - g["final_wte"]).abs().max() <= 1e-5
    assert (m2[1].bias - g["final_b"]).abs().max() <= 1e-5


def _run(seed_model, dropout, fn, steps, path, **kw):
    m = tiny(seed_model, dropout)
    opt = torch.optim.AdamW(m.parameters(), lr=0.05, weight_decay=0.01)
    torch.manual_seed(1000)  # même graine au départ de chaque session
    res = c.train_resumable(m, opt, fn, steps, path, **kw)
    return m, res


def test_reprise_identique_bit_a_bit_avec_dropout(tmp_path):
    fn = batches(3, 12)
    ref, r_ref = _run(0, 0.5, fn, 12, tmp_path / "ref.pt", ckpt_every=5)
    path = tmp_path / "coupe.pt"
    with pytest.raises(Crash):
        _run(0, 0.5, crashing(fn, 8), 12, path, ckpt_every=5)
    m, res = _run(
        42, 0.5, fn, 12, path, ckpt_every=5
    )  # le RNG de la reprise est volontairement autre
    assert res["resumed_from"] == 5
    assert res["losses"] == r_ref["losses"]  # égalité exacte, pas une tolérance
    assert same_params(m, ref)


def test_reprise_quand_tout_est_deja_fait(tmp_path):
    fn = batches(3, 6)
    path = tmp_path / "ck.pt"
    m, r1 = _run(0, 0.0, fn, 6, path, ckpt_every=4)
    m2, r2 = _run(7, 0.0, fn, 6, path, ckpt_every=4)
    assert r2 == {"step": 6, "losses": r1["losses"], "stopped": "fin", "resumed_from": 6}
    assert same_params(m, m2)
    m3, r3 = _run(7, 0.0, batches(3, 9), 9, path, ckpt_every=4)  # on prolonge : 3 pas de plus
    assert r3["resumed_from"] == 6 and r3["step"] == 9 and len(r3["losses"]) == 9


def test_points_de_controle_reguliers(tmp_path):
    fn = batches(3, 10)
    path = tmp_path / "ck.pt"
    with pytest.raises(Crash):
        _run(0, 0.0, crashing(fn, 9), 10, path, ckpt_every=4)
    assert c.load_checkpoint(path, tiny(0))["step"] == 8  # sauvés aux pas 4 et 8
    with pytest.raises(Crash):
        _run(0, 0.0, crashing(fn, 3), 10, tmp_path / "tot.pt", ckpt_every=4)
    assert not (tmp_path / "tot.pt").exists()  # coupure avant le premier point de contrôle


# ------------------------------------------------------------------ 4.5 budget de temps


class FakeClock:
    """Horloge factice : chaque lecture avance d'une seconde (0, 1, 2, ...)."""

    def __init__(self):
        self.t = -1.0
        self.reads = 0

    def __call__(self):
        self.t += 1.0
        self.reads += 1
        return self.t


def test_arret_avant_la_fin_de_session(tmp_path):
    fn = batches(3, 10)
    path = tmp_path / "ck.pt"
    clock = FakeClock()
    m, res = _run(0, 0.0, fn, 10, path, ckpt_every=100, deadline_s=3.5, clock=clock)
    # horloge lue au départ (0), puis avant chaque pas : 1, 2, 3 -> 3 pas ; 4 >= 3,5 -> arrêt
    assert res["stopped"] == "temps" and res["step"] == 3 and len(res["losses"]) == 3
    assert clock.reads == 5
    assert c.load_checkpoint(path, tiny(0))["step"] == 3  # sauvé à l'arrêt, même sans multiple
    ref, r_ref = _run(0, 0.0, fn, 10, tmp_path / "ref.pt", ckpt_every=100)
    m2, r2 = _run(9, 0.0, fn, 10, path, ckpt_every=100)  # session suivante, sans limite
    assert r2["resumed_from"] == 3 and r2["stopped"] == "fin"
    assert r2["losses"] == r_ref["losses"] and same_params(m2, ref)


# ------------------------------------------------------------------ 4.6 carnet


def test_carnet_structure_et_contenu(tmp_path):
    cells = c.colab_cells()
    assert cells and all(kind in ("markdown", "code") for kind, _ in cells)
    nb = c.make_notebook(cells)
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 4
    assert len(nb["cells"]) == len(cells)
    for cell, (kind, src) in zip(nb["cells"], cells, strict=True):
        assert cell["cell_type"] == kind and "".join(cell["source"]) == src
        if kind == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
    code = "\n".join(src for kind, src in cells if kind == "code")
    assert "nvidia-smi" in code and "--device cuda" in code and "-m gpu" in code
    assert "uv sync" not in code  # le verrou Linux installerait PyTorch CPU à la place de CUDA
    assert "pip install" in code and "torch" not in code.split("pip install", 1)[1].split("\n")[0]
    path = tmp_path / "carnet.ipynb"
    c.write_notebook(path, nb)
    assert json.loads(path.read_text(encoding="utf-8")) == nb
    assert c.scan_secrets(path.read_text(encoding="utf-8")) == []


# ------------------------------------------------------------------ 4.7 rapatrier sans fuite


def test_scan_des_secrets():
    fakes = {  # construits à l'exécution : aucun secret, même factice, n'est écrit tel quel
        "github": "gh" + "p_" + "A1b2C3d4" * 5,
        "huggingface": "h" + "f_" + "Z9y8X7w6" * 5,
        "cle_api": "s" + "k-" + "proj" + "Q" * 30,
        "aws": "AK" + "IA" + "ABCDEFGH" * 2,
        "chemin_prive": "C:" + "\\Users\\" + "camille\\Documents\\cours",
    }
    for kind, secret in fakes.items():
        found = c.scan_secrets(f"ligne avant\nla valeur {secret} est là\nligne après")
        assert found == [(2, kind)], (kind, found)
    assert c.scan_secrets("/home/" + "camille/projets/llm") == [(1, "chemin_prive")]
    assert c.scan_secrets("/Users/" + "camille/llm") == [(1, "chemin_prive")]
    clean = "uv run pytest -q\nhf_hub et sk-learn sont des noms de paquets\nGPU: Tesla\n"
    assert c.scan_secrets(clean) == []
    both = fakes["github"] + " puis " + fakes["aws"]
    assert c.scan_secrets(both) == [(1, "aws"), (1, "github")]  # triés, ligne puis type
    assert all(fakes["github"] not in str(x) for x in c.scan_secrets(fakes["github"]))


# ------------------------------------------------------------------ GPU


@pytest.mark.gpu
def test_reprise_sur_gpu(tmp_path):
    fn = batches(3, 6)
    m = tiny(0).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=0.05)
    gpu_fn = lambda s: tuple(t.cuda() for t in fn(s))  # noqa: E731
    with pytest.raises(Crash):
        c.train_resumable(m, opt, crashing(gpu_fn, 4), 6, tmp_path / "g.pt", ckpt_every=2)
    m2 = tiny(1).cuda()
    opt2 = torch.optim.AdamW(m2.parameters(), lr=0.05)
    res = c.train_resumable(m2, opt2, gpu_fn, 6, tmp_path / "g.pt", ckpt_every=2)
    assert res["resumed_from"] == 4 and res["step"] == 6
    assert c.environment_report()["gpu"]
