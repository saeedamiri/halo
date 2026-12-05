"""Right truncation for the verified fast tokenizer used by packed text bakes."""

import hashlib

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import supports_text_batch_encoding

# Pinned live backend with a non-expanding ByteLevel tokenizer and no normalization.
_PACKED_VOCAB_SIZE = 131_072
_PACKED_BACKEND_SHA256 = "c97c4d00511df22846e9a39c2f164de0716f63188ad7874fe29e67283920110c"


def resolve_packed_backend_state(tokenizer: PreTrainedTokenizerFast) -> str | None:
    """Return the verified backend state, or leave encoding on the ordinary backend."""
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


def build_packed_prefix_backend(serialized: str, width: int) -> Tokenizer:
    """Clone the pinned backend and limit BPE to the required right-truncated prefix."""
    backend = Tokenizer.from_str(serialized)
    backend.enable_truncation(max_length=width, direction="right", strategy="only_first", stride=0)
    return backend
