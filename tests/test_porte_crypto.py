"""Tests du scellement (portelib.crypto)."""

import pytest
from portelib import crypto


def test_seal_roundtrip():
    blob = crypto.seal(b"bonjour", "secret", aad="x/y")
    assert crypto.unseal(blob, "secret") == b"bonjour"


def test_wrong_secret_fails():
    blob = crypto.seal(b"bonjour", "secret")
    assert crypto.unseal(blob, "Secret") is None


def test_tampered_aad_fails():
    blob = crypto.seal(b"bonjour", "secret", aad="I-1/E1")
    blob["aad"] = "I-1/E2"
    assert crypto.unseal(blob, "secret") is None


def test_salt_and_nonce_are_fresh():
    a, b = crypto.seal(b"m", "s"), crypto.seal(b"m", "s")
    assert a["salt"] != b["salt"] and a["nonce"] != b["nonce"] and a["ct"] != b["ct"]


def test_ciphertext_has_gcm_tag():
    blob = crypto.seal(b"12345", "s")
    assert len(crypto.b64d(blob["ct"])) == 5 + 16  # format WebCrypto : tag concaténé


def test_key_hash():
    rec = crypto.key_hash("ka-lo-mi")
    assert crypto.key_matches("ka-lo-mi", rec)
    assert not crypto.key_matches("ka-lo-mu", rec)
    assert "ka-lo-mi" not in str(rec)


@pytest.mark.parametrize(
    "value,expected",
    [
        ((3, 12, 0), "[3,12,0]"),
        ([1, True], "[1,true]"),
        ("  UV   Sync ", '"uv sync"'),
        ({"b": 1, "a": [2]}, '{"a":[2],"b":1}'),
    ],
)
def test_canon(value, expected):
    assert crypto.canon(value) == expected


def test_canon_refuses_float():
    with pytest.raises(TypeError):
        crypto.canon([1.5])


def test_normalize_key():
    assert crypto.normalize_key(" Ka Lo-MI ") == "ka-lo-mi"


def test_pbkdf2_known_vector():
    # Vecteur RFC 7914 §11 (PBKDF2-HMAC-SHA256, c=1) : garantit la compatibilité WebCrypto.
    key = crypto.derive_key("passwd", b"salt", iterations=1)
    assert key.hex().startswith("55ac046e56e3089fec1691c22544b605")
