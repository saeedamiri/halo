"""Compile and bind the optional C best-fit-decreasing packer for Arrow document groups."""

import ctypes
import logging
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa

logger = logging.getLogger(__name__)

_INT32_MAX = np.iinfo(np.int32).max
_COMPILE_TIMEOUT_S = 20
_ID_TYPE = pa.list_(pa.int32())


class NativeBFDResultError(RuntimeError):
    """The native packer could not return a complete document group."""


@contextmanager
def native_bfd_library(scratch: Path) -> Iterator[ctypes.CDLL | None]:
    """Keep the per-bake compiler output alive while the packer uses it."""
    compiler = shutil.which("cc") if sys.platform == "linux" and sys.byteorder == "little" else None
    if compiler is None:
        logger.info("Using Arrow BFD packing because no supported C compiler is available")
        yield None
        return
    with TemporaryDirectory(prefix="bfd-", dir=scratch) as directory:
        library_path = Path(directory) / "packed_bfd.so"
        command = [
            compiler,
            "-O1",
            "-pipe",
            "-std=c11",
            "-shared",
            "-fPIC",
            "-fvisibility=hidden",
            str(Path(__file__).with_name("packed_bfd.c")),
            "-o",
            str(library_path),
        ]
        library = None
        try:
            subprocess.run(command, capture_output=True, check=True, timeout=_COMPILE_TIMEOUT_S)
            library = ctypes.CDLL(str(library_path))
            entry = library.pack_bfd_ids
            pointer = ctypes.c_void_p
            entry.argtypes = [pointer, pointer, ctypes.c_uint32, ctypes.c_uint32, pointer, pointer, pointer, pointer]
            entry.restype = ctypes.c_int
        except (OSError, AttributeError, subprocess.SubprocessError) as exc:
            logger.warning("Native BFD setup failed (%s), using Arrow BFD packing", exc)
            library = None
        yield library


def pack_native_bfd(ids: pa.ListArray, width: int, library: ctypes.CDLL) -> pa.Table:
    """Pack one nonempty int32 document group, keeping the values buffers alive through the C call."""
    if ids.type != _ID_TYPE or not 0 < len(ids) <= _INT32_MAX or not 0 < width <= _INT32_MAX or ids.null_count:
        raise ValueError("Native BFD needs nonempty int32 lists and a positive int32 width")
    values = ids.values
    if values.null_count:
        raise ValueError("Native BFD cannot pack null token IDs")
    offsets = ids.offsets.to_numpy()
    lengths = np.diff(offsets.astype(np.int64))
    if offsets[0] < 0 or offsets[-1] > len(values) or np.any(lengths <= 0):
        raise ValueError("Native BFD needs positive document lengths within the token buffer")
    token_count = np.minimum(lengths, width).sum()
    if token_count > _INT32_MAX:
        raise ValueError("Native BFD output exceeds int32 offsets")
    output = np.empty(int(token_count), dtype=np.int32)
    segments = np.empty(len(ids), dtype=np.int32)
    token_ends = np.empty(len(ids) + 1, dtype=np.int32)
    segment_ends = np.empty_like(token_ends)
    count = library.pack_bfd_ids(
        values.buffers()[1].address + values.offset * output.itemsize,
        offsets.ctypes.data,
        len(ids),
        width,
        output.ctypes.data,
        segments.ctypes.data,
        token_ends.ctypes.data,
        segment_ends.ctypes.data,
    )
    if not 0 < count <= len(ids) or token_ends[count] != token_count or segment_ends[count] != len(ids):
        raise NativeBFDResultError("Native BFD did not return every token and document in its input group")
    if count < len(ids):
        # Arrow only exposes the slice size for a NumPy view, which would keep the full offsets alive.
        token_ends = token_ends[: count + 1].copy()
        segment_ends = segment_ends[: count + 1].copy()
    return pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(token_ends, output),
            "seq_lengths": pa.ListArray.from_arrays(segment_ends, segments),
        }
    )
