"""Encode capped Arrow text windows using the pinned packed tokenizer's lexer."""

import ctypes
import hashlib
import json
import logging
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import tokenizers
from tokenizers import Regex, normalizers, pre_tokenizers

from halo.data.preprocessed import packed_text

logger = logging.getLogger(__name__)

_PROPERTIES = (r"\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}", r"\p{Ll}\p{Lm}\p{Lo}\p{M}", r"\p{L}", r"\p{N}", r"\s")
_SCALAR_LIMIT = 0x110000
_CLASSES_SHA256 = "746f46b08f67d5e197fd565cd49a850b0122c478bf68164432ee1a8eefafe2f2"
_BYTE_VISIBLE = tuple(range(33, 127)) + tuple(range(161, 173)) + tuple(range(174, 256))
_ID_LIMIT = np.iinfo(np.int32).max


def _build_classes() -> np.ndarray:
    """Keep the live regex engine's matching scalars as indices, including overlapping classes."""
    flags = np.zeros(_SCALAR_LIMIT, dtype=np.uint8)
    relevant = normalizers.Replace(Regex(r"[^\p{L}\p{N}\p{M}\s]+"), "")
    keep = [normalizers.Replace(Regex(f"[^{pattern}]+"), "") for pattern in _PROPERTIES]
    for start, stop in ((0, 0xD800), (0xE000, _SCALAR_LIMIT)):
        for left in range(start, stop, 16_384):
            scalars = np.arange(left, min(left + 16_384, stop), dtype="<u4")
            source = relevant.normalize_str(scalars.tobytes().decode("utf-32-le"))
            if source:
                for bit, select in enumerate(keep):
                    indices = np.frombuffer(select.normalize_str(source).encode("utf-32-le"), dtype="<u4")
                    flags[indices] |= 1 << bit
    return flags


def _byte_alphabet() -> np.ndarray:
    known = {value: chr(value) for value in _BYTE_VISIBLE}
    for index, value in enumerate(value for value in range(256) if value not in known):
        known[value] = chr(256 + index)
    if set(known.values()) != set(pre_tokenizers.ByteLevel.alphabet()):
        raise ValueError("Unexpected ByteLevel alphabet")
    alphabet = np.full(512, -1, dtype=np.int16)
    for byte, symbol in known.items():
        alphabet[ord(symbol)] = byte
    return alphabet


def _tables(library: ctypes.CDLL, flags: np.ndarray, state: bytes) -> int | None:
    """Locate the ordered tables in a fingerprinted ByteLevel snapshot."""
    additions = re.search(rb'"added_tokens"\s*:\s*(\[.*?\])\s*,\s*"normalizer"', state, re.DOTALL)
    vocab = re.search(rb'"vocab"\s*:\s*{', state)
    merges = re.search(rb'}\s*,\s*"merges"\s*:\s*\[', state)
    if not additions or not vocab or not merges:
        raise ValueError("Unexpected layout in the pinned tokenizer")
    literals = b"".join(item["content"].encode() + b"\0" for item in json.loads(additions[1]))
    last_id = state.rindex(b":", vocab.end(), merges.start())
    word_count = int(state[last_id + 1 : merges.start()]) + 1
    # Distinct pairs can produce the same word. Brackets inside strings only increase this upper bound.
    rank_limit = state.count(b"[", merges.end())
    alphabet = _byte_alphabet()
    return library.create_encoder(
        flags.ctypes.data,
        alphabet.ctypes.data,
        state,
        len(state),
        vocab.end(),
        merges.end(),
        word_count,
        rank_limit,
        literals,
        len(literals),
    )


def _bind(path: Path, compiler: str) -> ctypes.CDLL:
    library = path / "packed_prefix_lexer.so"
    subprocess.run(
        [
            compiler,
            "-O3",
            "-std=c11",
            "-shared",
            "-fPIC",
            "-fvisibility=hidden",
            str(Path(__file__).with_name("packed_prefix_lexer.c")),
            "-o",
            str(library),
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )
    lib = ctypes.CDLL(str(library))
    ptr, u32, size, boolean = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_bool
    lib.create_encoder.argtypes = [ptr, ptr, ctypes.c_char_p, size, size, size, u32, u32, ctypes.c_char_p, u32]
    lib.create_encoder.restype = ptr
    lib.release_encoder.argtypes = [ptr]
    lib.release_encoder.restype = None
    lib.encode_batch.argtypes = [ptr, ptr, size, ptr, size, ptr, u32, boolean, u32, ctypes.c_int32, ptr, u32, ptr, ptr]
    lib.encode_batch.restype = ctypes.c_int
    return lib


class NativePrefixEncoder:
    """Own the immutable plan and create independent output buffers per call."""

    def __init__(self, library: ctypes.CDLL, handle: int, flags: np.ndarray):
        self._library = library
        self._handle = handle
        self._flags = flags  # The C plan borrows the Unicode table for every encoding call.

    def _encode_arrow(self, text: pa.Array, width: int, eos: int | None) -> tuple[pa.ListArray, np.ndarray] | None:
        large = pa.types.is_large_string(text.type)
        if not (large or pa.types.is_string(text.type)) or not 0 < width <= _ID_LIMIT:
            return None
        valid, offsets, data = text.buffers()
        wire = np.frombuffer(
            offsets, dtype="<i8" if large else "<i4", count=len(text) + 1, offset=text.offset * (8 if large else 4)
        )
        if not 0 <= wire[0] <= wire[-1] <= data.size:
            return None
        lengths = np.diff(wire.astype(np.int64, copy=False))
        if np.any(lengths < 0):
            return None
        # Match the queue's per-document upper bound, including retained capacity before concatenation.
        capacity = int(np.minimum(lengths + (eos is not None), width).sum())
        if capacity > _ID_LIMIT:
            return None
        values = np.empty(capacity, dtype=np.int32)
        result_offsets = np.empty(len(text) + 1, dtype=np.int32)
        status = np.empty(len(text), dtype=np.uint8)
        used = self._library.encode_batch(
            self._handle,
            data.address,
            data.size,
            offsets.address,
            text.offset,
            None if valid is None else valid.address,
            len(text),
            large,
            width,
            -1 if eos is None else eos,
            values.ctypes.data,
            capacity,
            result_offsets.ctypes.data,
            status.ctypes.data,
        )
        if not 0 <= used <= capacity:
            return None
        ids = pa.ListArray.from_arrays(
            result_offsets, pa.Array.from_buffers(pa.int32(), used, [None, pa.py_buffer(values)])
        )
        return ids, status

    def encode(
        self, text: pa.Array, width: int, eos: int | None, fallback: Callable[[list[str]], pa.ListArray]
    ) -> pa.ListArray:
        """Return a capped subbatch, using the reference tokenizer for unproved rows."""
        native = self._encode_arrow(text, width, eos)
        if native is None:
            return fallback(text.to_pylist())
        ids, status = native
        failures = status.nonzero()[0]
        if not len(failures):
            return ids
        # Materialize only unproved documents. The normal binding owns their exact IDs and errors.
        batch = fallback(text.take(pa.array(failures)).to_pylist())
        if len(batch) != len(failures):
            raise ValueError("Rejected fallback rows would change the packed group")
        slices = []
        previous = 0
        for index, row in enumerate(failures.tolist()):
            if row > previous:
                slices.append(ids.slice(previous, row - previous))
            slices.append(batch.slice(index, 1))
            previous = row + 1
        if previous < len(text):
            slices.append(ids.slice(previous))
        return pa.concat_arrays(slices)


@contextmanager
def native_prefix_encoder(verified_state: str | bytes, scratch: Path) -> Iterator[NativePrefixEncoder | None]:
    """Keep the optional compiler output and plan alive for the admitted packed backend."""
    compiler = shutil.which("cc") if sys.platform == "linux" and sys.byteorder == "little" else None
    snapshot = verified_state.encode() if isinstance(verified_state, str) else verified_state
    if compiler is None or tokenizers.__version__ != "0.23.1" or not packed_text.is_packed_snapshot(snapshot):
        yield None
        return
    with TemporaryDirectory(prefix="prefix-lexer-", dir=scratch) as temporary:
        try:
            library = _bind(Path(temporary), compiler)
        except (OSError, AttributeError, subprocess.SubprocessError) as exc:
            logger.warning("Native packed tokenizer setup failed (%s), using the reference prefix encoder", exc)
            yield None
            return
        flags = _build_classes()
        if hashlib.sha256(flags).hexdigest() != _CLASSES_SHA256:
            logger.warning("The regex Unicode table changed, using the reference prefix encoder")
            yield None
            return
        handle = _tables(library, flags, snapshot)
        if not handle:
            logger.warning("Native BPE table construction failed, using the reference prefix encoder")
            yield None
            return
        try:
            yield NativePrefixEncoder(library, handle, flags)
        finally:
            library.release_encoder(handle)
