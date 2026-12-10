"""`Encoding`: pre-tokenize, run BPE per piece, handle special tokens. API mirrors tiktoken's."""

from __future__ import annotations

import functools
import unicodedata
from collections.abc import Collection, Mapping, Sequence
from typing import Literal

import regex

from . import _backend
from ._backend import Backend
from .core import byte_pair_encode

AllowedSpecial = Literal["all"] | Collection[str]


class Encoding:
    def __init__(
        self,
        name: str,
        *,
        pat_str: str,
        mergeable_ranks: Mapping[bytes, int],
        special_tokens: Mapping[str, int] | None = None,
        explicit_n_vocab: int | None = None,
        backend: Backend | None = None,
        normalizer: Literal["NFC", "NFKC"] | None = None,
    ) -> None:
        """`backend`: "rust" (default when built), or "python" for the reference code.
        `normalizer`: Unicode normalization applied to input text first (e.g. Qwen2 uses NFC)."""
        if normalizer not in (None, "NFC", "NFKC"):
            raise ValueError(f"unsupported normalizer {normalizer!r}")
        self.normalizer = normalizer
        special_tokens = dict(special_tokens or {})
        missing = [b for b in range(256) if bytes([b]) not in mergeable_ranks]
        if missing:
            raise ValueError(
                f"mergeable_ranks lacks {len(missing)} single bytes, e.g. {missing[:5]}"
            )
        ids = list(mergeable_ranks.values())
        if len(set(ids)) != len(ids):
            raise ValueError("mergeable_ranks has duplicate ranks")
        clash = set(special_tokens.values()) & set(ids)
        if clash:
            raise ValueError(f"special token ids collide with ranks: {sorted(clash)[:5]}")

        self.name = name
        self.pat_str = pat_str
        self.mergeable_ranks = dict(mergeable_ranks)
        self.special_tokens = special_tokens
        self.max_token_value = max(ids + list(special_tokens.values()))
        if explicit_n_vocab is not None and explicit_n_vocab != self.max_token_value + 1:
            raise ValueError(f"explicit_n_vocab={explicit_n_vocab} != max id + 1")

        self._pat = regex.compile(pat_str)
        self._decoder: dict[int, bytes] = {r: b for b, r in self.mergeable_ranks.items()}
        self._decoder.update({r: s.encode("utf-8") for s, r in special_tokens.items()})
        self._cache: dict[bytes, list[int]] = {}
        self.backend: Backend = _backend.resolve(backend)
        self._core = (
            _backend.core().CoreBPE(self.mergeable_ranks, special_tokens, pat_str)
            if self.backend == "rust"
            else None
        )

    def __repr__(self) -> str:
        return f"<Encoding {self.name!r} n_vocab={self.n_vocab} backend={self.backend}>"

    @property
    def n_vocab(self) -> int:
        return self.max_token_value + 1

    @property
    def special_tokens_set(self) -> set[str]:
        return set(self.special_tokens)

    # -- encoding ---------------------------------------------------------------------------

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode, treating special-token strings as ordinary text."""
        text = self._normalize(text)
        if self._core is not None:
            try:
                return self._core.encode_ordinary(text)
            except UnicodeEncodeError:  # lone surrogates; rare, so fix only on failure
                return self._core.encode_ordinary(_fix_surrogates(text))
        text = _fix_surrogates(text)
        out: list[int] = []
        for m in self._pat.finditer(text):
            out.extend(self._encode_piece(m.group().encode("utf-8")))
        return out

    def encode(
        self,
        text: str,
        *,
        allowed_special: AllowedSpecial = frozenset(),
        disallowed_special: AllowedSpecial = "all",
    ) -> list[int]:
        """Encode; special tokens in `allowed_special` become their id, any other special
        token in `disallowed_special` raises (it usually means untrusted text is being fed in)."""
        text = self._normalize(_fix_surrogates(text))
        allowed, disallowed = self._special_sets(allowed_special, disallowed_special)
        self._check_disallowed(text, disallowed)
        if not allowed:
            return self.encode_ordinary(text)
        if self._core is not None:
            return self._core.encode_with_special(text, allowed)

        out: list[int] = []
        start = 0
        for m in _special_regex(frozenset(allowed)).finditer(text):
            out.extend(self.encode_ordinary(text[start : m.start()]))
            out.append(self.special_tokens[m.group()])
            start = m.end()
        out.extend(self.encode_ordinary(text[start:]))
        return out

    def encode_ordinary_batch(
        self, texts: Sequence[str], *, num_threads: int | None = None
    ) -> list[list[int]]:
        """Encode many texts; the Rust backend runs them in parallel with the GIL released
        (`num_threads=None`: one thread per core)."""
        if self._core is None:
            return [self.encode_ordinary(t) for t in texts]
        return self._core_batch([self._normalize(t) for t in texts], None, num_threads)

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        num_threads: int | None = None,
        allowed_special: AllowedSpecial = frozenset(),
        disallowed_special: AllowedSpecial = "all",
    ) -> list[list[int]]:
        """`encode` for many texts, in parallel on the Rust backend."""
        if self._core is None:
            return [self.encode(t, allowed_special=allowed_special,
                                disallowed_special=disallowed_special) for t in texts]
        allowed, disallowed = self._special_sets(allowed_special, disallowed_special)
        texts = [self._normalize(t) for t in texts]
        for t in texts:
            self._check_disallowed(t, disallowed)
        return self._core_batch(texts, allowed or None, num_threads)

    def _core_batch(self, texts, allowed, num_threads):
        try:
            return self._core.encode_batch(texts, allowed, num_threads)
        except UnicodeEncodeError:
            return self._core.encode_batch([_fix_surrogates(t) for t in texts], allowed,
                                           num_threads)

    def pretokenize(self, text: str) -> list[str]:
        """The pieces BPE runs on (merges never cross piece boundaries)."""
        text = self._normalize(_fix_surrogates(text))
        if self._core is not None:
            return _backend.core().pretokenize(self.pat_str, text)
        return self._pat.findall(text)

    def _normalize(self, text: str) -> str:
        if self.normalizer is None or unicodedata.is_normalized(self.normalizer, text):
            return text
        return unicodedata.normalize(self.normalizer, text)

    def _special_sets(
        self, allowed_special: AllowedSpecial, disallowed_special: AllowedSpecial
    ) -> tuple[set[str], set[str]]:
        allowed = (
            self.special_tokens_set
            if allowed_special == "all"
            else set(allowed_special) & self.special_tokens_set
        )
        disallowed = (
            self.special_tokens_set - allowed
            if disallowed_special == "all"
            else set(disallowed_special)
        )
        return allowed, disallowed

    @staticmethod
    def _check_disallowed(text: str, disallowed: set[str]) -> None:
        # substring tests are much cheaper than a regex scan for the usual handful of specials
        if disallowed and any(t in text for t in disallowed):
            found = _special_regex(frozenset(disallowed)).search(text)
            token = found.group() if found else next(t for t in disallowed if t in text)
            raise ValueError(
                f"text contains disallowed special token {token!r}; pass it in "
                "allowed_special to encode it as a special token, or "
                "disallowed_special=() to encode it as ordinary text"
            )

    def encode_single_token(self, text_or_bytes: str | bytes) -> int:
        b = text_or_bytes.encode("utf-8") if isinstance(text_or_bytes, str) else text_or_bytes
        if b in self.mergeable_ranks:
            return self.mergeable_ranks[b]
        s = b.decode("utf-8", errors="replace")
        if s in self.special_tokens:
            return self.special_tokens[s]
        raise KeyError(text_or_bytes)

    def _encode_piece(self, piece: bytes) -> list[int]:
        hit = self._cache.get(piece)
        if hit is None:
            hit = byte_pair_encode(piece, self.mergeable_ranks)
            if len(self._cache) < 100_000:
                self._cache[piece] = hit
        return hit

    # -- decoding ---------------------------------------------------------------------------

    def decode_bytes(self, tokens: Sequence[int]) -> bytes:
        if self._core is not None:
            try:
                return self._core.decode_bytes(tokens)
            except OverflowError:  # negative or > u32: cannot be a token id
                pass
        try:
            return b"".join(self._decoder[t] for t in tokens)
        except KeyError as e:
            raise KeyError(f"unknown token id {e.args[0]}") from None

    def decode(self, tokens: Sequence[int], errors: str = "replace") -> str:
        """Tokens need not end on a UTF-8 boundary, hence errors="replace" by default."""
        return self.decode_bytes(tokens).decode("utf-8", errors=errors)

    def decode_single_token_bytes(self, token: int) -> bytes:
        return self.decode_bytes([token])

    def decode_tokens_bytes(self, tokens: Sequence[int]) -> list[bytes]:
        return [self.decode_single_token_bytes(t) for t in tokens]


@functools.lru_cache(maxsize=64)
def _special_regex(tokens: frozenset[str]) -> regex.Pattern[str]:
    # longest first so that a token that is a prefix of another never wins
    return regex.compile("|".join(regex.escape(t) for t in sorted(tokens, key=len, reverse=True)))


def _fix_surrogates(text: str) -> str:
    """Lone surrogates cannot be UTF-8 encoded; replace them with U+FFFD like tiktoken does."""
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
