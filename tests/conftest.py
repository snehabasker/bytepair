from __future__ import annotations

import pytest

from bpe_forge import train_bpe

CORPUS = [
    "the cat sat on the mat. the cat ate the rat.",
    "Low lower lowest; newer newest wider widest!",
    "def encode(text): return [ord(c) for c in text]  # 123 4567",
    "Grüße aus München — naïve café, 東京 and emoji 🙂🙂.",
] * 20


@pytest.fixture(scope="session")
def trained():
    return train_bpe(CORPUS, 300, special_tokens=["<|endoftext|>", "<|pad|>"])
