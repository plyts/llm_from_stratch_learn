#!/usr/bin/env python3
"""porte.py : portes et clés de passage du parcours (section 5 bis).

Commandes élève
  python porte.py enonce I-1            affiche les exercices de la porte (+ indices débloqués)
  python porte.py init I-1              crée les fichiers page blanche de la porte
  python porte.py test I-2              page blanche : même suite de tests que la référence
  python porte.py check I-1             teste tes réponses, affiche les fragments gagnés (dans le désordre)
  python porte.py open I-2 <clé>        vérifie la clé et déchiffre le bloc suivant

Commandes tuteur / maintenance (n'affichent jamais une syllabe)
  python porte.py tuteur-jeton I-1 E6 --note 17
  python porte.py ci-verify [--scan]    vérifie toutes les portes avec les solutions de référence
  python porte.py maint-build-gate I-1  (ré)génère une porte : nouveaux exercices, nouvelle clé
  python porte.py maint-seal-block I-2  scelle build/blocks/I-2 avec la clé de la porte précédente

Ceci est un verrou pédagogique, pas une sécurité forte : les solutions de
référence sont dans le dépôt (la CI en a besoin) et tu t'engages à ne pas les lire.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import getpass
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))

from portelib import core, crypto  # noqa: E402

STATE = Path(os.environ.get("PORTE_STATE", ROOT / "progress" / "porte_state.json"))
HINT_EVERY = 3


def _load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {}


def _save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")


def _student_dir(bloc: str, override: str | None) -> Path:
    return Path(override) if override else ROOT / "exercises" / bloc


def cmd_enonce(args) -> int:
    gate = core.load_gate(args.bloc)
    st = _load_state().get(args.bloc, {})
    print(f"# Porte {gate['porte']} : {gate['titre']}\n")
    for ex in gate["exercices"]:
        s = st.get(ex["id"], {})
        flag = "RÉUSSI" if s.get("reussi") else f"{s.get('echecs', 0)} échec(s)"
        print(f"## {ex['id']} [{ex['type']}] {ex['titre']} — étape « {ex['etape']} » — {flag}")
        print(ex["enonce"])
        shown_data = {k: v for k, v in ex["donnees"].items() if k not in ("code_bogue", "idx")}
        if shown_data:
            print("Données :", json.dumps(shown_data, ensure_ascii=False))
        n_hints = min(len(ex["indices"]), s.get("echecs", 0) // HINT_EVERY)
        for i in range(n_hints):
            print(f"  Indice {i + 1} : {ex['indices'][i]}")
        print()
    return 0


def cmd_init(args) -> int:
    gate_mod = core.gate_module(args.bloc)
    d = _student_dir(args.bloc, args.dossier)
    d.mkdir(parents=True, exist_ok=True)
    if hasattr(gate_mod, "INIT_FILES"):  # porte Rust (S4) : une crate et des réponses
        files = {d / rel: content for rel, content in gate_mod.INIT_FILES.items()}
    else:
        files = {
            d / f"porte_{core.REGISTRY[args.bloc]}.py": gate_mod.SKELETON,
            d / "reponses.toml": gate_mod.ANSWERS_TEMPLATE,
        }
    for path, content in files.items():
        if path.exists():
            print(f"déjà présent, non écrasé : {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            print(f"créé : {path}")
    return 0


def cmd_check(args) -> int:
    gate = core.load_gate(args.bloc)
    answers = core.gate_module(args.bloc).student_answers(
        gate, _student_dir(args.bloc, args.dossier)
    )
    state = _load_state()
    st = state.setdefault(args.bloc, {})
    won = []
    for ex in gate["exercices"]:
        s = st.setdefault(ex["id"], {"echecs": 0, "reussi": False})
        ans = answers.get(ex["id"])
        frag = None if ans is None else core.try_fragment(gate, ex, ans)
        if frag is not None:
            if not s["reussi"]:
                s["reussi"], s["date"] = True, _dt.date.today().isoformat()
            won.append(frag)
            print(f"PASS  {ex['id']} {ex['titre']}")
        elif ans is None:
            print(f"SKIP  {ex['id']} {ex['titre']} (pas de réponse ou exception)")
        else:
            if not s["reussi"]:
                s["echecs"] += 1
            print(f"ERROR {ex['id']} {ex['titre']} (échecs : {s['echecs']})")
            n = s["echecs"] // HINT_EVERY
            if 0 < n <= len(ex["indices"]) and s["echecs"] % HINT_EVERY == 0:
                print(f"      nouvel indice débloqué : {ex['indices'][n - 1]}")
    _save_state(state)
    random.SystemRandom().shuffle(won)
    print(f"\nFragments gagnés : {len(won)}/{len(gate['exercices'])} (présentés dans le désordre)")
    for f in won:
        shown = core.MASK if core.masked() else f["fragment"]
        print(f"  [{f['etape']}] {shown}")
    if len(won) == len(gate["exercices"]):
        print(
            "\nTous les exercices sont réussis. Remets les fragments dans l'ordre logique du module,"
            f"\njoins-les par des tirets, puis : python porte.py open {gate['bloc_suivant']} <clé>"
        )
    return 0 if len(won) == len(gate["exercices"]) else 1


def cmd_open(args) -> int:
    if not core.block_path(args.bloc).exists():
        print(f"Le bloc {args.bloc} n'est pas encore scellé dans le dépôt (pas encore produit).")
        rec_gate = [g for g, n in core.NEXT_BLOCK.items() if n == args.bloc]
        if rec_gate:
            gate = core.load_gate(rec_gate[0])
            ok = crypto.key_matches(crypto.normalize_key(args.cle), gate["cle"])
            print("Clé : " + ("CORRECTE (gardée par toi, hors dépôt)" if ok else "INCORRECTE"))
            return 0 if ok else 1
        return 1
    try:
        names = core.open_block(args.bloc, args.cle)
    except (PermissionError, ValueError) as e:  # clé fausse, ou entrée d'archive refusée
        print(f"ÉCHEC : {e}")
        return 1
    state = _load_state()
    state.setdefault("_ouvertures", {})[args.bloc] = _dt.date.today().isoformat()
    _save_state(state)
    print(f"Bloc {args.bloc} ouvert : {len(names)} fichier(s) extrait(s).")
    for n in names:
        print("  ", n)
    return 0


PAGE_BLANCHE = {
    # bloc : (fichiers de tests, fichier de l'élève)
    "I-1": (["exercises/I-1/test_page_blanche.py"], "exercises/I-1/porte_i1.py"),
    "I-2": (["tests/test_i2_pytorch.py", "tests/test_golden_i2.py"], "exercises/I-2/i2_pytorch.py"),
    "I-3": (["tests/test_i3_micrograd.py"], "exercises/I-3/i3_micrograd.py"),
    "S1-1": (["tests/test_s1_1_bpe.py"], "exercises/S1-1/s1_1_bpe.py"),
    "S1-2": (["tests/test_s1_2_data.py"], "exercises/S1-2/s1_2_data.py"),
    "S1-3": (["tests/test_s1_3_embeddings.py"], "exercises/S1-3/s1_3_embeddings.py"),
    "S1-4": (["tests/test_s1_4_attention.py"], "exercises/S1-4/s1_4_attention.py"),
    "S1-5": (["tests/test_s1_5_block.py"], "exercises/S1-5/s1_5_block.py"),
    "S1-6": (["tests/test_s1_6_gpt.py"], "exercises/S1-6/s1_6_gpt.py"),
    "S2-1": (["tests/test_s2_1_pretrain.py"], "exercises/S2-1/s2_1_pretrain.py"),
    "S2-2": (["tests/test_s2_2_decoding.py"], "exercises/S2-2/s2_2_decoding.py"),
    "S2-3": (["tests/test_s2_3_weights.py"], "exercises/S2-3/s2_3_weights.py"),
    "S2-4": (["tests/test_s2_4_classify.py"], "exercises/S2-4/s2_4_classify.py"),
    "S2-5": (["tests/test_s2_5_instructions.py"], "exercises/S2-5/s2_5_instructions.py"),
    "S2-6": (
        ["tests/test_s2_6_distant.py", "tests/test_s2_6_reproduction.py"],
        "exercises/S2-6/s2_6_distant.py",
    ),
    "S3-1": (["tests/test_s3_1_llama.py"], "exercises/S3-1/s3_1_llama.py"),
    "S3-2": (["tests/test_s3_2_qwen3.py"], "exercises/S3-2/s3_2_qwen3.py"),
    "S3-3": (["tests/test_s3_3_deepseek.py"], "exercises/S3-3/s3_3_deepseek.py"),
    "S3-4": (["tests/test_s3_4_olmo.py"], "exercises/S3-4/s3_4_olmo.py"),
    "S3-5": (
        ["tests/test_s3_5_mistral_gemma3.py"],
        "exercises/S3-5/s3_5_mistral_gemma3.py",
    ),
    "S3-6": (["tests/test_s3_6_gpt_oss.py"], "exercises/S3-6/s3_6_gpt_oss.py"),
    "S3-7": (["tests/test_s3_7_glm_kimi.py"], "exercises/S3-7/s3_7_glm_kimi.py"),
    "S3-8": (["tests/test_s3_8_hybride.py"], "exercises/S3-8/s3_8_hybride.py"),
}


PAGE_BLANCHE_RUST = {
    # bloc : (crate de référence, dont on prend tests/ et Cargo.toml ; dossier src/ de l'élève)
    "S4a-1": ("rust/s4a-1-debutant", "exercises/S4a-1/src"),
    "S4a-2": ("rust/s4a-2-tenseur", "exercises/S4a-2/src"),
    "S4a-3": ("rust/s4a-3-autograd", "exercises/S4a-3/src"),
    "S4a-4": ("rust/s4a-4-gpt2", "exercises/S4a-4/src"),
    "S4b-1": ("rust/s4b-1-candle", "exercises/S4b-1/src"),
    "S4b-2": ("rust/s4b-2-modeles", "exercises/S4b-2/src"),
}


def _test_rust(args) -> int:
    """Page blanche Rust : src/ de l'élève + tests/ de référence, assemblés sous build/, cargo test."""
    from portelib import rust

    crate_ref, default = PAGE_BLANCHE_RUST[args.bloc]
    src = Path(args.fichier or default)
    if not src.is_absolute():
        src = ROOT / src
    if src.is_file() and src.name == "lib.rs":
        src = src.parent
    if not (src / "lib.rs").is_file():
        print(f"{src / 'lib.rs'} introuvable (ouvre le bloc {args.bloc}, ou donne --fichier)")
        return 2
    crate = ROOT / crate_ref
    vu = src.relative_to(ROOT) if src.is_relative_to(ROOT) else src  # pas de dossier personnel
    print(f"Suite de référence {crate_ref}/tests sur {vu} (cargo test)")
    dest = rust.assembler(src, crate / "tests", ROOT / "build" / "page_blanche" / args.bloc)
    r = rust.cargo_test(dest)
    print(r.sortie)
    if not r.compile:
        print(f"{args.bloc} : ton code ne compile pas (erreurs de cargo ci-dessus).")
        return r.code
    for nom in r.echecs:
        print(f"  ÉCHEC {nom}")
    print(f"{args.bloc} : {r.reussis} réussi(s), {len(r.echecs)} échoué(s)")
    return r.code


def cmd_test(args) -> int:
    """Lance sur le code de l'élève la même suite de tests que sur la référence."""
    if args.bloc in PAGE_BLANCHE_RUST:
        return _test_rust(args)
    tests, default = PAGE_BLANCHE[args.bloc]
    impl = args.fichier or default
    env = dict(os.environ, IMPL=impl)
    print(f"Suite de référence {tests} sur {impl}")
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *tests], cwd=ROOT, env=env
    ).returncode


def cmd_tuteur(args) -> int:
    gate = core.load_gate(args.bloc)
    ex = {e["id"]: e for e in gate["exercices"]}[args.exercice]
    if ex["type"] != "expliquer":
        print("cet exercice n'est pas une explication notée")
        return 2
    if args.note < ex["donnees"]["note_min"]:
        print(f"note {args.note}/20 < {ex['donnees']['note_min']} : pas de jeton.")
        return 1
    print(core.jeton_tuteur(args.bloc, args.exercice, ex["donnees"]["sel_tuteur"]))
    return 0


def _tracked_files() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True
    )
    return [ROOT / p for p in out.stdout.splitlines() if p]


def cmd_ci_verify(args) -> int:
    ok_all = True
    secrets_found = []
    for gate_id in core.REGISTRY:
        if not core.gate_path(gate_id).exists():
            print(f"{gate_id}: ABSENTE")
            ok_all = False
            continue
        gate = core.load_gate(gate_id)
        smod = core.solutions_module(gate_id)
        ref = smod.reference_answers(gate)
        try:
            key = core.reference_key(gate_id)
            fragments_ok = True
        except RuntimeError:
            key, fragments_ok = None, False
        wrong_fails = all(
            core.try_fragment(gate, ex, core.mutate(ref[ex["id"]])) is None
            for ex in gate["exercices"]
        )
        bad_key_fails = key is not None and not crypto.key_matches(key + "-x", gate["cle"])
        nxt = core.NEXT_BLOCK.get(gate_id)
        block_ok = "N/A"
        if key is not None and nxt and core.block_path(nxt).exists():
            import tempfile

            with tempfile.TemporaryDirectory() as tmp:
                try:
                    names = core.open_block(nxt, key, Path(tmp))
                    block_ok = "OK" if f"guides/{nxt}.html" in names else "ÉCHEC (guide absent)"
                except Exception:  # noqa: BLE001
                    block_ok = "ÉCHEC"
        if args.scan and key is not None:
            parts = key.split("-")
            needles = [key] + ["-".join(parts[i : i + 3]) for i in range(len(parts) - 2)]
            for path in _tracked_files():
                if path.is_file() and path.stat().st_size < 50_000_000:
                    try:
                        text = path.read_text(encoding="utf-8", errors="ignore")
                    except OSError:
                        continue
                    if any(n in text for n in needles):
                        secrets_found.append(str(path.relative_to(ROOT)))
        if block_ok == "OK":
            # le contenu scellé ne doit pas exister en clair dans le dépôt
            rec_names = set()
            import tempfile as _tf

            with _tf.TemporaryDirectory() as tmp2:
                # seuls les guides comptent : l'élève peut commiter son code page blanche
                rec_names = {
                    n for n in core.open_block(nxt, key, Path(tmp2)) if n.startswith("guides/")
                }
            tracked = {str(p.relative_to(ROOT)) for p in _tracked_files()}
            if rec_names & tracked:
                block_ok = f"ÉCHEC (en clair : {len(rec_names & tracked)} fichier(s))"
        ok = fragments_ok and wrong_fails and bad_key_fails and block_ok in ("OK", "N/A")
        ok_all &= ok
        print(
            f"{gate_id}: fragments={'OK' if fragments_ok else 'ÉCHEC'} "
            f"mauvaises_reponses_refusees={'OK' if wrong_fails else 'ÉCHEC'} "
            f"mauvaise_cle_refusee={'OK' if bad_key_fails else 'ÉCHEC'} bloc_suivant={block_ok}"
        )
        del key
    if args.scan:
        print(
            "secrets_en_clair="
            + ("OK (0)" if not secrets_found else f"ÉCHEC ({len(secrets_found)})")
        )
        for p in secrets_found:
            print("  fichier en cause :", p)
        ok_all &= not secrets_found
    print("VERDICT", "OK" if ok_all else "ÉCHEC")
    return 0 if ok_all else 1


def cmd_build_gate(args) -> int:
    core.build_gate(args.bloc)
    print(f"porte {args.bloc} générée : {core.gate_path(args.bloc).relative_to(ROOT)}")
    return 0


def cmd_seal_block(args) -> int:
    prev = [g for g, n in core.NEXT_BLOCK.items() if n == args.bloc]
    if not prev:
        print("aucune porte n'ouvre ce bloc")
        return 2
    out = core.seal_block(args.bloc, prev[0])
    print(f"bloc {args.bloc} scellé : {out.relative_to(ROOT)}")
    return 0


# ------------------------------------------------------------------- copie de secours

EXAMENS = {
    "install": "I-EXAM",
    "s1": "S1-EXAM",
    "s2": "S2-EXAM",
    "s3": "S3-EXAM",
    "s4a": "S4a-EXAM",
    "s4": "S4-EXAM",
    "s5": "S5-EXAM",
}
SECOURS = ROOT / "secours"
PHRASE_MIN = 16


def _secours_path(scenario: str) -> Path:
    return SECOURS / f"{scenario}.enc.json"


def _journal_secours(action: str, scenario: str) -> None:
    """Chaque usage est consigné (sans aucun secret) dans progress/secours_usage.json."""
    path = ROOT / "progress" / "secours_usage.json"
    log = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    log.append(
        {
            "date": _dt.datetime.now().isoformat(timespec="seconds"),
            "action": action,
            "scenario": scenario,
        }
    )
    path.write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")


def cmd_secours_ecrire(args) -> int:
    """Chiffre la clé d'un scénario avec la phrase de secours de l'élève (saisies masquées)."""
    exam = EXAMENS[args.scenario]
    out = _secours_path(args.scenario)
    if out.exists() and not args.remplacer:
        print(f"{out.relative_to(ROOT)} existe déjà (--remplacer pour l'écraser).")
        return 2
    gate = core.load_gate(exam)
    key = crypto.normalize_key(
        args.cle_stdin.readline()
        if args.cle_stdin
        else getpass.getpass(f"Clé de {exam} (masquée) : ")
    )
    if not crypto.key_matches(key, gate["cle"]):
        print(f"Clé incorrecte pour {exam} : rien n'est écrit.")
        return 1
    phrase = (
        args.cle_stdin.readline().rstrip("\n")
        if args.cle_stdin
        else getpass.getpass("Phrase de secours (masquée) : ")
    )
    again = (
        args.cle_stdin.readline().rstrip("\n")
        if args.cle_stdin
        else getpass.getpass("Phrase de secours, encore : ")
    )
    if phrase != again:
        print("Les deux saisies diffèrent : rien n'est écrit.")
        return 1
    if len(phrase) < PHRASE_MIN:
        print(f"Phrase trop courte (au moins {PHRASE_MIN} caractères) : rien n'est écrit.")
        return 1
    payload = json.dumps({"scenario": args.scenario, "examen": exam, "cle": key}).encode()
    rec = {
        "format": 1,
        "scenario": args.scenario,
        "examen": exam,
        "copie": crypto.seal(payload, phrase, aad=f"secours/{args.scenario}"),
    }
    SECOURS.mkdir(exist_ok=True)
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    del key, phrase, again
    _journal_secours("ecrire", args.scenario)
    print(f"Copie de secours écrite : {out.relative_to(ROOT)} (chiffrée ; tu peux la commiter).")
    return 0


def cmd_secours_lire(args) -> int:
    """Affiche la clé d'un scénario à partir de la copie de secours (usage consigné)."""
    path = _secours_path(args.scenario)
    if not path.exists():
        print(f"Aucune copie de secours pour « {args.scenario} ».")
        return 2
    rec = json.loads(path.read_text(encoding="utf-8"))
    phrase = (
        args.cle_stdin.readline().rstrip("\n")
        if args.cle_stdin
        else getpass.getpass("Phrase de secours (masquée) : ")
    )
    raw = crypto.unseal(rec["copie"], phrase)
    if raw is None:
        print("Phrase incorrecte.")
        return 1
    _journal_secours("lire", args.scenario)
    data = json.loads(raw)
    print(f"Clé de {data['examen']} : {core.MASK if core.masked() else data['cle']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="porte.py", description="Portes et clés de passage.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in [("enonce", cmd_enonce), ("init", cmd_init), ("check", cmd_check)]:
        p = sub.add_parser(name)
        p.add_argument("bloc")
        p.add_argument("--dossier", help="dossier du code élève (défaut : exercises/<bloc>)")
        p.set_defaults(fn=fn)
    p = sub.add_parser("open")
    p.add_argument("bloc")
    p.add_argument("cle")
    p.set_defaults(fn=cmd_open)
    p = sub.add_parser("test", help="page blanche : même suite de tests que la référence")
    p.add_argument("bloc")
    p.add_argument(
        "--fichier", help="fichier de l'élève, ou dossier src/ en Rust (défaut selon le bloc)"
    )
    p.set_defaults(fn=cmd_test)
    p = sub.add_parser("tuteur-jeton")
    p.add_argument("bloc")
    p.add_argument("exercice")
    p.add_argument("--note", type=float, required=True)
    p.set_defaults(fn=cmd_tuteur)
    p = sub.add_parser("ci-verify")
    p.add_argument("--scan", action="store_true", help="cherche la clé en clair dans le dépôt")
    p.set_defaults(fn=cmd_ci_verify)
    for name, fn in [("secours-ecrire", cmd_secours_ecrire), ("secours-lire", cmd_secours_lire)]:
        p = sub.add_parser(name, help="copie de secours d'une clé de scénario (phrase de l'élève)")
        p.add_argument("scenario", choices=sorted(EXAMENS))
        p.add_argument("--cle-stdin", type=argparse.FileType("r"), help=argparse.SUPPRESS)
        if fn is cmd_secours_ecrire:
            p.add_argument("--remplacer", action="store_true")
        p.set_defaults(fn=fn)
    p = sub.add_parser("maint-build-gate")
    p.add_argument("bloc")
    p.set_defaults(fn=cmd_build_gate)
    p = sub.add_parser("maint-seal-block")
    p.add_argument("bloc")
    p.set_defaults(fn=cmd_seal_block)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
