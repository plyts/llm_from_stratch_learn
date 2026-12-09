"""S1-1 Tokenisation : Byte Pair Encoding sur octets, écrit de zéro.

Inspiré de l'idée de minbpe d'Andrej Karpathy (https://github.com/karpathy/minbpe, MIT) : BPE
sur les octets UTF-8, découpage préalable par regex comme GPT-2, et reconstruction des fusions de
GPT-2 à partir des rangs publiés par tiktoken. Code réécrit pour ce parcours (voir CREDITS.md).

Vocabulaire : un identifiant -> une suite d'octets. Les 256 premiers sont les octets eux-mêmes ;
chaque fusion (a, b) -> n ajoute l'identifiant n = octets(a) + octets(b).
"""

from __future__ import annotations

from collections.abc import Iterable

import regex

# Motif de découpage de GPT-2, dans la variante exacte de tiktoken (quantificateurs possessifs).
# Les fusions ne traversent jamais la frontière entre deux morceaux : « dog. » ne devient pas un token.
GPT2_SPLIT_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"""
)

Pair = tuple[int, int]


def get_stats(ids: Iterable[int], counts: dict[Pair, int] | None = None) -> dict[Pair, int]:
    """Compte les paires adjacentes. [1, 2, 3, 1, 2] -> {(1, 2): 2, (2, 3): 1, (3, 1): 1}."""
    counts = {} if counts is None else counts
    ids = list(ids)
    for pair in zip(ids, ids[1:], strict=False):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids: list[int], pair: Pair, idx: int) -> list[int]:
    """Remplace chaque occurrence de `pair` par `idx`, de gauche à droite, sans chevauchement."""
    out: list[int] = []
    i, n = 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(idx)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BasicTokenizer:
    """BPE sur le texte entier, sans découpage préalable."""

    def __init__(self) -> None:
        self.merges: dict[
            Pair, int
        ] = {}  # (a, b) -> nouvel identifiant, dans l'ordre d'apprentissage
        self.special_tokens: dict[str, int] = {}
        self.vocab: dict[int, bytes] = self._build_vocab()

    # --------------------------------------------------------------- vocabulaire
    def _base_bytes(self) -> dict[int, bytes]:
        return {i: bytes([i]) for i in range(256)}

    def _build_vocab(self) -> dict[int, bytes]:
        vocab = self._base_bytes()
        for (a, b), idx in self.merges.items():  # ordre d'insertion = ordre des fusions
            vocab[idx] = vocab[a] + vocab[b]
        return vocab

    # --------------------------------------------------------------- entraînement
    def _chunks(self, text: str) -> list[str]:
        return [text]

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        assert vocab_size >= 256
        chunks = [list(c.encode("utf-8")) for c in self._chunks(text)]
        self.merges = {}
        for i in range(vocab_size - 256):
            stats: dict[Pair, int] = {}
            for ids in chunks:
                get_stats(ids, stats)
            if not stats:
                break
            pair = max(stats, key=stats.get)  # à égalité : la première paire rencontrée
            idx = 256 + i
            chunks = [merge(ids, pair, idx) for ids in chunks]
            self.merges[pair] = idx
            if verbose:
                print(f"fusion {i + 1}: {pair} -> {idx} ({stats[pair]} occurrences)")
        self.vocab = self._build_vocab()

    # --------------------------------------------------------------- encodage
    def _encode_bytes(self, data: bytes) -> list[int]:
        ids = list(data)
        while len(ids) >= 2:
            stats = get_stats(ids)
            # la fusion apprise le plus tôt d'abord (c'est l'ordre dans lequel elles ont été créées)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in self._chunks(text):
            out.extend(self._encode_bytes(chunk.encode("utf-8")))
        return out

    def encode(self, text: str) -> list[int]:
        return self._encode_ordinary(text)

    def decode(self, ids: Iterable[int]) -> str:
        inv_special = {v: k.encode("utf-8") for k, v in self.special_tokens.items()}
        data = b"".join(inv_special[i] if i in inv_special else self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")


class RegexTokenizer(BasicTokenizer):
    """BPE après découpage par le motif de GPT-2, avec tokens spéciaux."""

    def __init__(self, pattern: str = GPT2_SPLIT_PATTERN) -> None:
        self.pattern = pattern
        self._compiled = regex.compile(pattern)
        super().__init__()

    def _chunks(self, text: str) -> list[str]:
        return self._compiled.findall(text)

    def register_special_tokens(self, special: dict[str, int]) -> None:
        self.special_tokens = dict(special)

    def encode(self, text: str, allowed_special: str = "none_raise") -> list[int]:
        """allowed_special : "all" (reconnus), "none" (texte ordinaire) ou "none_raise" (erreur)."""
        if allowed_special == "none" or not self.special_tokens:
            return self._encode_ordinary(text)
        if allowed_special == "none_raise":
            found = [s for s in self.special_tokens if s in text]
            if found:
                raise ValueError(
                    f"token spécial dans le texte : {found[0]!r} (allowed_special='all' ?)"
                )
            return self._encode_ordinary(text)
        if allowed_special != "all":
            raise ValueError(f"allowed_special inconnu : {allowed_special!r}")
        split = "(" + "|".join(regex.escape(s) for s in self.special_tokens) + ")"
        out: list[int] = []
        for part in regex.split(split, text):
            if part in self.special_tokens:
                out.append(self.special_tokens[part])
            elif part:
                out.extend(self._encode_ordinary(part))
        return out


def recover_merges(mergeable_ranks: dict[bytes, int]) -> dict[Pair, int]:
    """Retrouve les fusions (a, b) -> rang à partir des rangs de tiktoken.

    Pour chaque token de plus d'un octet, on rejoue le BPE sur ses octets en n'autorisant que les
    rangs strictement inférieurs au sien : il reste exactement deux morceaux, ses deux parents.
    """
    merges: dict[Pair, int] = {}
    for token, rank in sorted(mergeable_ranks.items(), key=lambda kv: kv[1]):
        if len(token) == 1:
            continue
        parts = [bytes([b]) for b in token]
        while len(parts) > 2:
            best_i, best_rank = None, None
            for i in range(len(parts) - 1):
                r = mergeable_ranks.get(parts[i] + parts[i + 1])
                if r is not None and r < rank and (best_rank is None or r < best_rank):
                    best_i, best_rank = i, r
            assert best_i is not None
            parts = parts[:best_i] + [parts[best_i] + parts[best_i + 1]] + parts[best_i + 2 :]
        merges[(mergeable_ranks[parts[0]], mergeable_ranks[parts[1]])] = rank
    return merges


class GPT2Tokenizer(RegexTokenizer):
    """Le tokenizer de GPT-2, reconstruit à partir des rangs publiés (tiktoken « gpt2 »).

    Particularité : dans GPT-2, l'identifiant d'un octet seul n'est pas l'octet lui-même (les
    octets imprimables passent en premier). On traduit donc octet -> identifiant avant le BPE.
    """

    def __init__(self) -> None:
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        ranks: dict[bytes, int] = enc._mergeable_ranks
        self.byte_to_id = {b: ranks[bytes([b])] for b in range(256)}
        super().__init__(enc._pat_str)
        self.merges = recover_merges(ranks)
        self.vocab = self._build_vocab()
        self.register_special_tokens({"<|endoftext|>": enc.eot_token})
        self._cache: dict[bytes, list[int]] = {}

    def _base_bytes(self) -> dict[int, bytes]:
        if not hasattr(self, "byte_to_id"):
            return super()._base_bytes()
        return {i: bytes([b]) for b, i in self.byte_to_id.items()}

    def _encode_bytes(self, data: bytes) -> list[int]:
        hit = self._cache.get(data)
        if hit is not None:
            return hit
        ids = [self.byte_to_id[b] for b in data]
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        self._cache[data] = ids
        return ids


def compression_ratio(text: str, tok: BasicTokenizer) -> float:
    """Octets UTF-8 par token : plus c'est haut, plus le tokenizer compresse."""
    return len(text.encode("utf-8")) / len(tok.encode(text))
