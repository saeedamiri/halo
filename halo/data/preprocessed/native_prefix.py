"""Encode capped Arrow text windows using the pinned packed tokenizer's lexer."""

import ctypes
import hashlib
import json
import logging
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

_PROPERTIES = (r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]", r"\p{L}", r"\p{N}", r"\s")
_SCALAR_LIMIT = 0x110000
_CLASSES_SHA256 = "746f46b08f67d5e197fd565cd49a850b0122c478bf68164432ee1a8eefafe2f2"
_BYTE_VISIBLE = tuple(range(33, 127)) + tuple(range(161, 173)) + tuple(range(174, 256))
_ID_LIMIT = np.iinfo(np.int32).max


def _build_classes() -> np.ndarray:
    """Paint each live regex property independently in bounded scalar blocks."""
    flags = np.zeros(_SCALAR_LIMIT, dtype=np.uint8)
    for index, pattern in enumerate(_PROPERTIES):
        painter = normalizers.Replace(Regex(pattern), "\0")
        if normalizers.Replace(Regex(pattern), "X").normalize_str("\0") == "X":
            flags[0] |= 1 << index
        for start, stop in ((1, 0xD800), (0xE000, _SCALAR_LIMIT)):
            for left in range(start, stop, 32_768):
                right = min(left + 32_768, stop)
                source = "".join(map(chr, range(left, right)))
                painted = np.frombuffer(painter.normalize_str(source).encode("utf-32-le"), dtype="<u4")
                if len(painted) != right - left:
                    raise ValueError("Pinned regex property did not preserve scalar positions")
                flags[left:right] |= (painted == 0).astype(np.uint8) << index
    return flags


def _byte_symbols() -> dict[int, str]:
    known = {value: chr(value) for value in _BYTE_VISIBLE}
    for index, value in enumerate(value for value in range(256) if value not in known):
        known[value] = chr(256 + index)
    if set(known.values()) != set(pre_tokenizers.ByteLevel.alphabet()):
        raise ValueError("Unexpected ByteLevel alphabet")
    return known


def _tables(state: str) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray, bytes]:
    spec = json.loads(state)
    model = spec["model"]
    vocab = model["vocab"]
    symbols = _byte_symbols()
    decode = str.maketrans({symbol: chr(byte) for byte, symbol in symbols.items()})
    raw_words = bytearray()
    entries = []
    for word, token in vocab.items():
        raw = word.translate(decode).encode("latin-1")
        entries.append((len(raw_words), len(raw), token))
        raw_words.extend(raw)
    ranks = [(vocab[left], vocab[right], vocab[left + right]) for left, right in model["merges"]]
    byte_ids = [vocab[symbols[byte]] for byte in range(256)]
    literals = b"\0".join(item["content"].encode() for item in spec["added_tokens"]) + b"\0"
    return (
        bytes(raw_words),
        np.asarray(entries, np.uint32),
        np.asarray(ranks, np.uint32),
        np.asarray(byte_ids, np.uint32),
        literals,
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
    lib.create_encoder.argtypes = [ptr, ptr, ctypes.c_char_p, ptr, u32, ptr, u32, ctypes.c_char_p, u32]
    lib.create_encoder.restype = ptr
    lib.release_encoder.argtypes = [ptr]
    lib.release_encoder.restype = None
    lib.encode_batch.argtypes = [ptr, ptr, size, ptr, size, ptr, u32, boolean, u32, ctypes.c_int32, ptr, u32, ptr, ptr]
    lib.encode_batch.restype = ctypes.c_int
    return lib


class NativePrefixEncoder:
    """Own the immutable plan and create independent output buffers per call."""

    def __init__(self, library: ctypes.CDLL, handle: int, flags: np.ndarray, words: bytes):
        self._library = library
        self._handle = handle
        self._plan_buffers = flags, words  # The C plan borrows these for every encoding call.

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
def native_prefix_encoder(verified_state: str, scratch: Path) -> Iterator[NativePrefixEncoder | None]:
    """Keep the optional compiler output and plan alive for the admitted packed backend."""
    compiler = shutil.which("cc") if sys.platform == "linux" and sys.byteorder == "little" else None
    if (
        compiler is None
        or tokenizers.__version__ != "0.23.1"
        or hashlib.sha256(verified_state.encode()).hexdigest() != packed_text._PACKED_BACKEND_SHA256
    ):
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
        words, entries, ranks, byte_ids, literals = _tables(verified_state)
        handle = library.create_encoder(
            flags.ctypes.data,
            byte_ids.ctypes.data,
            words,
            entries.ctypes.data,
            len(entries),
            ranks.ctypes.data,
            len(ranks),
            literals,
            len(literals),
        )
        if not handle:
            yield None
            return
        del entries, ranks, byte_ids, literals
        try:
            yield NativePrefixEncoder(library, handle, flags, words)
        finally:
            library.release_encoder(handle)
