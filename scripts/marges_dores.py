"""Marge des tenseurs dorés : quelle part de sa tolérance chaque test de tenseur doré utilise.

    uv run python scripts/marges_dores.py            # tous les tests test_tenseur_dore*
    uv run python scripts/marges_dores.py s3_2 s3_7  # seulement les fichiers qui contiennent ces noms

Les tests sont joués par pytest, tels quels (fixtures comprises). `torch.allclose` est enveloppé
pour relever, sur les comparaisons qui passent, l'écart max |a - b| et la part de tolérance
max |a - b| / (atol + rtol |b|). Une part proche de 1 annonce un test fragile : un autre CPU (autres
noyaux float32) peut le faire échouer. Pour imiter d'autres CPU : ATEN_CPU_CAPABILITY=default|avx2
et MKL_ENABLE_INSTRUCTIONS=SSE4_2|AVX2.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


class Releve:
    def __init__(self) -> None:
        self.mesures: dict[str, list[float]] = {}
        self.etats: dict[str, str] = {}
        self.courant = ""
        self.orig = torch.allclose

    def allclose(self, a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
        ok = self.orig(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)
        if ok:
            d = (a.double() - b.double()).abs()
            m = self.mesures.setdefault(self.courant, [0.0, 0.0])
            m[0] = max(m[0], d.max().item())
            m[1] = max(m[1], (d / (atol + rtol * b.double().abs())).max().item())
        return ok

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        self.courant = item.nodeid
        torch.allclose = self.allclose
        try:
            yield
        finally:
            torch.allclose = self.orig

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            self.etats[report.nodeid] = "PASS" if report.passed else "ÉCHEC"


def main() -> int:
    os.chdir(ROOT)
    choix = sys.argv[1:]
    fichiers = sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests").glob("test_*.py")
        if "def test_tenseur_dore" in p.read_text(encoding="utf-8")
        and (not choix or any(c in p.stem for c in choix))
    )
    r = Releve()
    args = ["-q", "-p", "no:cacheprovider", "-m", "not gpu", "-k", "test_tenseur_dore"]
    pytest.main(
        [*args, "--no-header", "-o", "console_output_style=classic", *fichiers], plugins=[r]
    )
    print(
        f"\njeu d'instructions : "
        f"ATEN_CPU_CAPABILITY={os.environ.get('ATEN_CPU_CAPABILITY', '(auto)')} "
        f"MKL_ENABLE_INSTRUCTIONS={os.environ.get('MKL_ENABLE_INSTRUCTIONS', '(auto)')}"
    )
    for nodeid, etat in sorted(r.etats.items()):
        if nodeid not in r.mesures:
            print(f"  {nodeid:<70} {etat:<6} non mesuré (aucun torch.allclose qui passe)")
            continue
        ecart, part = r.mesures[nodeid]
        print(f"  {nodeid:<70} {etat:<6} écart max {ecart:.2e}  part de tolérance {part:.2f}")
    return 1 if "ÉCHEC" in r.etats.values() else 0


if __name__ == "__main__":
    sys.exit(main())
