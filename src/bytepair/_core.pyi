"""Type stubs for the Rust extension module (rust/src/py.rs)."""

from collections.abc import Mapping

class CoreBPE:
    def __init__(
        self, ranks: Mapping[bytes, int], special_tokens: Mapping[str, int], pattern: str
    ) -> None: ...
    @property
    def pretokenizer_kind(self) -> str: ...
    def encode_ordinary(self, text: str) -> list[int]: ...
    def encode_with_special(self, text: str, allowed: set[str]) -> list[int]: ...
    def encode_batch(
        self,
        texts: list[str],
        allowed: set[str] | None = None,
        num_threads: int | None = None,
    ) -> list[list[int]]: ...
    def decode_bytes(self, tokens: list[int]) -> bytes: ...

def pretokenize(pattern: str, text: str, fancy: bool = False) -> list[str]: ...
def train(
    texts: list[str],
    target: int,
    pattern: str,
    min_frequency: int,
    num_threads: int | None = None,
) -> tuple[list[bytes], list[tuple[bytes, bytes]], str]: ...
def extend(
    texts: list[str],
    base_ranks: dict[bytes, int],
    pattern: str,
    next_id: int,
    n_new: int,
    min_frequency: int,
    num_threads: int | None = None,
) -> tuple[list[bytes], list[tuple[bytes, bytes]], str]: ...
