"""S1-1 Tokenisation : BPE sur octets fait main, puis tokenizer GPT-2 identique à tiktoken.

Écrits AVANT le code (tests d'abord). La même suite tourne sur la page blanche :
    uv run python porte.py test S1-1
"""

from pathlib import Path

import pytest
import regex
import tiktoken
from portelib.impl import load
from safetensors.torch import load_file

bpe = load("s1.s1_1_bpe")
ROOT = Path(__file__).resolve().parents[1]

TEXTES = [
    "Hello world! The quick brown fox jumps over the lazy dog.",
    "Bonjour, ça va ? L'élève écrit « déjà » et « où ».",
    "def f(x):\n    return x ** 2  # carré\n\n\n",
    "Nombres : 3.14159, 1 000 000, 2026-12-09, 0x1F.",
    "Emoji 👋🏽 et 漢字 et اَلْعَرَبِيَّةُ",
    "   espaces   multiples   et fin avec espaces   ",
    "it's we'll they've I'm you're she'd",
]


@pytest.fixture(scope="module")
def gpt2():
    return bpe.GPT2Tokenizer()


@pytest.fixture(scope="module")
def ref():
    return tiktoken.get_encoding("gpt2")


# ---------------------------------------------------------------- briques


def test_get_stats_compte_les_paires_adjacentes():
    assert bpe.get_stats([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    counts = {(1, 2): 5}
    bpe.get_stats([1, 2], counts)  # mise à jour en place
    assert counts == {(1, 2): 6}


def test_merge_remplace_sans_chevauchement():
    assert bpe.merge([1, 2, 3, 1, 2], (1, 2), 4) == [4, 3, 4]
    assert bpe.merge([5, 5, 5], (5, 5), 6) == [6, 5]  # de gauche à droite
    assert bpe.merge([], (1, 2), 3) == []


# ---------------------------------------------------------- BPE de base


def test_basic_entrainement_exemple_classique():
    tok = bpe.BasicTokenizer()
    tok.train("aaabdaaabac", 256 + 3)
    assert len(tok.merges) == 3
    assert list(tok.merges.items())[0] == ((97, 97), 256)  # « aa » est la paire la plus fréquente
    ids = tok.encode("aaabdaaabac")
    assert len(ids) < len("aaabdaaabac")
    assert tok.decode(ids) == "aaabdaaabac"
    assert len(tok.vocab) == 259 and tok.vocab[256] == b"aa"


def test_basic_aller_retour_unicode():
    tok = bpe.BasicTokenizer()
    tok.train(" ".join(TEXTES), 256 + 40)
    for t in TEXTES:
        assert tok.decode(tok.encode(t)) == t


def test_entrainement_deterministe():
    a, b = bpe.BasicTokenizer(), bpe.BasicTokenizer()
    a.train(TEXTES[1] * 5, 300)
    b.train(TEXTES[1] * 5, 300)
    assert a.merges == b.merges


# ---------------------------------------------------------- découpage regex


def test_motif_gpt2_identique_a_tiktoken(ref):
    assert bpe.GPT2_SPLIT_PATTERN == ref._pat_str
    assert regex.findall(bpe.GPT2_SPLIT_PATTERN, "Hello world's 123  !") == [
        "Hello",
        " world",
        "'s",
        " 123",
        " ",
        " !",
    ]


def test_regex_ne_fusionne_jamais_par_dessus_les_morceaux():
    tok = bpe.RegexTokenizer()
    tok.train(" ".join(TEXTES) * 3, 256 + 60)
    for idx in tok.merges.values():
        piece = tok.vocab[idx].decode("utf-8", errors="replace")
        if "�" in piece:
            continue  # morceau d'un caractère multi-octets : pas de test de motif
        assert regex.findall(bpe.GPT2_SPLIT_PATTERN, piece) == [piece], piece
    for t in TEXTES:
        assert tok.decode(tok.encode(t)) == t


# ---------------------------------------------------------------- GPT-2


def test_gpt2_taille_du_vocabulaire(gpt2):
    assert len(gpt2.merges) == 50000
    assert len(gpt2.vocab) + len(gpt2.special_tokens) == 50257
    assert gpt2.special_tokens == {"<|endoftext|>": 50256}


@pytest.mark.parametrize("texte", TEXTES)
def test_gpt2_identique_a_tiktoken(gpt2, ref, texte):
    ids = gpt2.encode(texte)
    assert ids == ref.encode(texte)
    assert gpt2.decode(ids) == texte


def test_gpt2_token_special(gpt2, ref):
    t = "fin du document<|endoftext|>début du suivant"
    assert gpt2.encode(t, allowed_special="all") == ref.encode(t, allowed_special="all")
    assert 50256 in gpt2.encode(t, allowed_special="all")
    with pytest.raises(ValueError):
        gpt2.encode(t)  # par défaut, un token spécial dans le texte est une erreur
    assert 50256 not in gpt2.encode(t, allowed_special="none")


def test_gpt2_tenseurs_dores(gpt2):
    g = load_file(ROOT / "golden" / "S1-1" / "gpt2_ids.safetensors")
    texte = bytes(g["texte_utf8"].tolist()).decode("utf-8")
    assert gpt2.encode(texte, allowed_special="all") == g["ids"].tolist()


def test_taux_de_compression(gpt2):
    t = TEXTES[0] * 20
    r = bpe.compression_ratio(t, gpt2)
    assert r == pytest.approx(len(t.encode("utf-8")) / len(gpt2.encode(t)))
    assert r > 3.0  # l'anglais courant : plusieurs octets par token
