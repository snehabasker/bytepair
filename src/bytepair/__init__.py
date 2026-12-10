"""bytepair: byte-level BPE tokenizers: training, and encoding byte-identical to tiktoken."""

from ._backend import DEFAULT as BACKEND
from .core import byte_pair_encode, byte_pair_merge
from .encoding import Encoding
from .hf import from_hf, save_hf, to_hf
from .io import dump_tiktoken_bpe, load_tiktoken_bpe
from .registry import get_encoding, list_encoding_names
from .train import TrainResult, extend_bpe, train_bpe

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("bytepair")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0+unknown"

__all__ = [
    "BACKEND",
    "Encoding",
    "TrainResult",
    "byte_pair_encode",
    "byte_pair_merge",
    "dump_tiktoken_bpe",
    "extend_bpe",
    "from_hf",
    "get_encoding",
    "list_encoding_names",
    "load_tiktoken_bpe",
    "save_hf",
    "to_hf",
    "train_bpe",
]
