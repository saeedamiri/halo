"""Right truncation for the verified fast tokenizer used by packed text bakes."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import tokenizers
import transformers
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import supports_text_batch_encoding

# Pinned live backend with a non-expanding ByteLevel tokenizer and no normalization.
_PACKED_VOCAB_SIZE = 131_072
_PACKED_EOS_TOKEN_ID = 2
_PACKED_BACKEND_SHA256 = "c97c4d00511df22846e9a39c2f164de0716f63188ad7874fe29e67283920110c"
_TOKENIZER_SHA256 = "2ba5b3330fd84d5376fcca797cfb3b42eee6241ce23e3271e6fb2a115a8751bd"
_LOCAL_FILES = (
    ("config.json", "113ea221dcf0dc7adc2af52ad84933a5830b663b679a4753a78a98f757de8737"),
    ("tokenizer_config.json", "3652d4cf7e8bd9f8d4cd9fd8df4ae7f47647a9846dadc6e45b1c09d8a88fc7ec"),
    ("tokenizer.json", _TOKENIZER_SHA256),
)


@dataclass(frozen=True)
class LocalPackedTokenizer:
    """Verified files for a raw BFD stream and any subsequent full replay."""

    snapshot: bytes
    configs: tuple[tuple[str, bytes], ...]

    @property
    def eos_token_id(self) -> int:
        return _PACKED_EOS_TOKEN_ID

    def __len__(self) -> int:
        return _PACKED_VOCAB_SIZE

    def save_snapshot(self, directory: Path) -> None:
        for name, content in self.configs:
            (directory / name).write_bytes(content)
        (directory / "tokenizer.json").write_bytes(self.snapshot)


def load_local_packed_tokenizer(model_path: str) -> LocalPackedTokenizer | None:
    """Read the exact local bundle whose frontend preserves the serialized backend."""
    if tokenizers.__version__ != "0.23.1" or transformers.__version__ != "5.24.1":
        return None
    directory = Path(model_path)
    overrides = ("added_tokens.json", "special_tokens_map.json", "additional_chat_templates")
    if any(os.path.lexists(directory / name) for name in overrides):
        return None
    # With the optional native frontend installed, AutoTokenizer can select this vocabulary instead.
    if os.path.lexists(directory / "tekken.json") and transformers.utils.is_mistral_common_available():
        return None
    files = {}
    try:
        for name, digest in _LOCAL_FILES:
            path = directory / name
            if not path.is_file():
                return None
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                return None
            files[name] = data
        # The frontend reads the template as UTF-8 even for raw text. Preserve it for ordinary replay.
        template = directory / "chat_template.jinja"
        if os.path.lexists(template):
            if not template.is_file():
                return None
            data = template.read_bytes()
            if not data.decode("utf-8"):
                return None
            files[template.name] = data
    except (OSError, UnicodeDecodeError):
        return None
    return LocalPackedTokenizer(files.pop("tokenizer.json"), tuple(files.items()))


def is_packed_snapshot(snapshot: bytes) -> bool:
    """Accept the original tokenizer file or the live backend's compact serialization."""
    return hashlib.sha256(snapshot).hexdigest() in (_TOKENIZER_SHA256, _PACKED_BACKEND_SHA256)


def resolve_packed_backend_state(tokenizer: PreTrainedTokenizerFast | LocalPackedTokenizer) -> str | bytes | None:
    """Return the verified backend state, or leave encoding on the ordinary backend."""
    if isinstance(tokenizer, LocalPackedTokenizer):
        return tokenizer.snapshot
    if not supports_text_batch_encoding(tokenizer) or len(tokenizer) != _PACKED_VOCAB_SIZE:
        return None
    backend = tokenizer.backend_tokenizer
    if backend.encode_special_tokens or backend.normalizer is not None:
        return None
    try:
        serialized = backend.to_str()
    except Exception:  # The binding raises a bare Exception for unserializable Python components.
        return None
    if hashlib.sha256(serialized.encode()).hexdigest() != _PACKED_BACKEND_SHA256:
        return None
    return serialized


def build_packed_prefix_backend(serialized: str | bytes, width: int) -> Tokenizer:
    """Build a private backend and limit BPE to the required right-truncated prefix."""
    backend = Tokenizer.from_buffer(serialized) if isinstance(serialized, bytes) else Tokenizer.from_str(serialized)
    backend.enable_truncation(max_length=width, direction="right", strategy="only_first", stride=0)
    return backend
