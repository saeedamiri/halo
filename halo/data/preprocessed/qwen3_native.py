"""Native byte-level splitting and BPE for the supported Qwen3 tokenizer state."""

import _ctypes
import codecs
import contextlib
import ctypes
import hashlib
import itertools
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import unicodedata
import weakref
from array import array
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import regex
import tokenizers
import transformers
from datasets import Features
from multiprocess import get_start_method

if sys.platform == "linux":
    import fcntl
elif sys.platform == "win32":
    import _winapi

_LIVE_TOKENIZER_SHA256 = "41e00eccf531cffc2e562d38bdd879d41e5044ea279af5b73c6a32aabcc8fe04"
_UNICODE_CLASSES_SHA256 = "c117b9d2e9f673508512245daf4bc1ed66a9c9912793218a4135954adac8e11b"
_QWEN_TOKENIZER_MODULE = "transformers.models.qwen2.tokenization_qwen2"
_EOS_TOKEN_ID = 151645
_LOCAL_TOKENIZER_FILES = (
    ("config.json", "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba"),
    ("tokenizer_config.json", "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3"),
    ("tokenizer.json", "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
)
_MAX_NATIVE_BYTES = 8 * 1024 * 1024
_UNICODE_BLOCK_SIZE = 4096
_INSPECT_ALL_PREFIX = 0x110000
_PYTHON_NFC = 2
_RUST_NFC = 3
_CLASS_PATTERNS = (r"\p{L}", r"\p{N}", r"\s")
_COMPILER_FLAGS = ("-x", "c", "-std=c11", "-O1", "-pipe")
_LINUX_COMPILER_FLAGS = ("-fPIC", "-fvisibility=hidden")
_COMPILER_TIMEOUT = 60
_ADDED_TOKENS = re.compile(rb'"added_tokens"\s*:\s*(\[.*?\])\s*,\s*"normalizer"', re.DOTALL)
_BPE_VOCABULARY = re.compile(rb'"vocab"\s*:\s*{')
_BPE_MERGES = re.compile(rb'}\s*,\s*"merges"\s*:\s*\[')
_NATIVE_SOURCE = Path(__file__).with_name("qwen3_split_bpe.c")
_PACK_SOURCE = Path(__file__).with_name("packed_bfd.c")
_FILE_SHARE_READ = 0x00000001
_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
_FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
_TOKEN_SCHEMA = pa.schema([("input_ids", pa.list_(pa.int32())), ("attention_mask", pa.list_(pa.int8()))])
QWEN3_TEXT_FEATURES = Features.from_arrow_schema(_TOKEN_SCHEMA)

_encoders: dict["Qwen3TextPlan", "_NativeQwen3"] = {}


@dataclass(frozen=True)
class _SerializedBPE:
    snapshot: bytes
    vocabulary_start: int
    merges_start: int
    base_size: int
    added_tokens: tuple[str, ...]
    vocabulary_size: int

    @classmethod
    def parse(cls, snapshot: bytes) -> "_SerializedBPE":
        """Locate the ID-ordered tables in a fingerprinted snapshot."""
        additions = _ADDED_TOKENS.search(snapshot)
        vocabulary = _BPE_VOCABULARY.search(snapshot)
        merges = _BPE_MERGES.search(snapshot, vocabulary.end()) if vocabulary else None
        if additions is None or vocabulary is None or merges is None:
            raise ValueError("The verified Qwen3 snapshot has an unexpected BPE layout")
        last_entry = snapshot.rindex(b":", vocabulary.end(), merges.start())
        base_size = int(snapshot[last_entry + 1 : merges.start()]) + 1
        tokens = json.loads(additions[1])
        return cls(
            snapshot,
            vocabulary.end(),
            merges.end(),
            base_size,
            tuple(token["content"] for token in tokens),
            base_size + sum(token["id"] >= base_size for token in tokens),
        )


@dataclass(frozen=True)
class LocalQwen3Tokenizer:
    """One verified local bundle for native and ordinary text tokenization."""

    bpe: _SerializedBPE
    configuration_files: tuple[tuple[str, bytes], ...]
    load_stock: Callable[[Path], transformers.PreTrainedTokenizerBase]

    def __len__(self) -> int:
        return self.bpe.vocabulary_size

    @cached_property
    def stock(self) -> transformers.PreTrainedTokenizerBase:
        # A split can fall back after the local model directory has changed.
        with tempfile.TemporaryDirectory(prefix="halo-qwen3-tokenizer-") as temporary:
            directory = Path(temporary)
            for name, content in self.configuration_files:
                (directory / name).write_bytes(content)
            (directory / "tokenizer.json").write_bytes(self.bpe.snapshot)
            tokenizer = self.load_stock(directory)
        if len(tokenizer) != len(self) or _supported_snapshot(tokenizer) is None:
            raise ValueError(
                "The verified Qwen3 files reconstructed an unexpected tokenizer. "
                "Check the tokenizer files and dependencies before retrying the bake."
            )
        return tokenizer


def load_local_qwen3_tokenizer(
    model_path: str,
    load_stock: Callable[[Path], transformers.PreTrainedTokenizerBase],
    *,
    encoder_build: "Qwen3EncoderBuild | None" = None,
) -> LocalQwen3Tokenizer | None:
    """Read the supported bundle afresh. Extra tokenizer overrides go through the ordinary loader."""
    compiler = _native_compiler() if _supported_versions() else None
    if compiler is None:
        return None
    directory = Path(model_path)
    overrides = ("special_tokens_map.json", "added_tokens.json", "chat_template.jinja", "additional_chat_templates")
    if any((directory / name).exists() for name in overrides):
        return None
    verified = {}
    try:
        for name, digest in _LOCAL_TOKENIZER_FILES:
            path = directory / name
            if name == "tokenizer.json" and encoder_build is not None and path.is_file():
                # The small configuration files have passed their digests. Source code compilation is independent
                # of the vocabulary bytes, which still have to pass verification before the library is used.
                encoder_build.start(compiler)
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != digest:
                return None
            verified[name] = content
    except OSError:
        return None
    # For these files, the pinned frontend only changes offset trimming and decoder settings in the serialized backend.
    # The native encoder and its added-token fallback both return only token IDs.
    return LocalQwen3Tokenizer(
        bpe=_SerializedBPE.parse(verified.pop("tokenizer.json")),
        configuration_files=tuple(verified.items()),
        load_stock=load_stock,
    )


@dataclass(frozen=True)
class _WorkerDigests:
    snapshot: str
    classes: str
    library: str


@dataclass(frozen=True)
class Qwen3TextPlan:
    library: Path
    source_sha256: str
    added_tokens: tuple[str, ...]
    eos_token_id: int
    worker_digests: _WorkerDigests | None = None

    @property
    def cache_key(self) -> dict[str, int | str]:
        key = {
            "qwen3_tokenizer": _LIVE_TOKENIZER_SHA256,
            "qwen3_split_bpe": self.source_sha256,
            "qwen3_unicode": _UNICODE_CLASSES_SHA256,
            "eos_token_id": self.eos_token_id,
        }
        if self.worker_digests is not None:
            key["qwen3_worker_snapshot"] = self.worker_digests.snapshot
            key["qwen3_worker_classes"] = self.worker_digests.classes
        return key


def _supported_versions() -> bool:
    return tokenizers.__version__ == "0.23.1" and transformers.__version__ == "5.24.1"


def _supported_snapshot(
    tokenizer: transformers.PreTrainedTokenizerBase | LocalQwen3Tokenizer,
) -> _SerializedBPE | None:
    if isinstance(tokenizer, LocalQwen3Tokenizer):
        return tokenizer.bpe
    canonical = getattr(sys.modules.get(_QWEN_TOKENIZER_MODULE), "Qwen2Tokenizer", None)
    if type(tokenizer) is not canonical or not _supported_versions():
        return None
    backend = tokenizer.backend_tokenizer
    if tokenizer.eos_token_id != _EOS_TOKEN_ID or tokenizer.split_special_tokens or backend.encode_special_tokens:
        return None
    snapshot = backend.to_str().encode()
    if hashlib.sha256(snapshot).hexdigest() != _LIVE_TOKENIZER_SHA256:
        return None
    return _SerializedBPE.parse(snapshot)


def _candidate_unicode_classes(
    original: str, hints: regex.Pattern, checks: list[tokenizers.normalizers.Replace]
) -> bytearray | None:
    classes = bytearray(len(original))
    groups = [[] for _ in checks]
    previous = 0
    for match in hints.finditer(original):
        first, last = match.span()
        category = match.lastindex
        groups[category].append(match.group())
        groups[0].append(original[previous:first])
        classes[first:last] = bytes([1 << (category - 1)]) * (last - first)
        previous = last
    groups[0].append(original[previous:])
    for check, group in zip(checks, groups, strict=True):
        chars = "".join(group)
        if chars and check.normalize_str(chars) != "\0":
            return None
    return classes


def _mark_unicode_classes(original: str, replacements: list[tokenizers.normalizers.Replace]) -> bytearray | None:
    classes = bytearray(len(original))
    for bit, replace in enumerate(replacements):
        marked = replace.normalize_str(original)
        if len(original) != len(marked):
            return None
        for match in re.finditer("\0+", marked):
            first, last = match.span()
            if any(classes[first:last]):
                return None
            classes[first:last] = bytes([1 << bit]) * (last - first)
    return classes


def _unicode_classes() -> bytearray | None:
    contractions = tokenizers.pre_tokenizers.Split(tokenizers.Regex(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"), "isolated")
    for spelling in ("s", "S", "\u017f", "T", "RE", "ve", "M", "Ll", "D"):
        prefix = "'" + spelling
        if contractions.pre_tokenize_str(prefix + "?") != [
            (prefix, (0, len(prefix))),
            ("?", (len(prefix), len(prefix) + 1)),
        ]:
            return None
    classes = bytearray(0x110000)
    # The hint engine can use another Unicode version. Verify every group with the live tokenizer,
    # including that no scalar belongs to two classes. Reclassify blocks with any disagreement.
    hints = regex.compile("|".join(f"({pattern}+)" for pattern in _CLASS_PATTERNS))
    categories = [rf"[^{''.join(_CLASS_PATTERNS)}]"]
    for expected in _CLASS_PATTERNS:
        others = "".join(pattern for pattern in _CLASS_PATTERNS if pattern != expected)
        categories.append(rf"[{expected}&&[^{others}]]")
    checks = [tokenizers.normalizers.Replace(tokenizers.Regex(rf"\A{category}+\z"), "\0") for category in categories]
    # Two unclassified NULs collapse to one match marker.
    if checks[0].normalize_str("\0\0") != "\0":
        return None
    replacements = [tokenizers.normalizers.Replace(tokenizers.Regex(pattern), "\0") for pattern in _CLASS_PATTERNS]
    # Reserve NUL for match markers in the block scans.
    for low, high in ((1, 0xD800), (0xE000, 0x110000)):
        for start in range(low, high, _UNICODE_BLOCK_SIZE):
            stop = min(start + _UNICODE_BLOCK_SIZE, high)
            codepoints = np.arange(start, stop, dtype="<u4")
            original = codepoints.tobytes().decode("utf-32-le")
            block = _candidate_unicode_classes(original, hints, checks)
            if block is None:
                block = _mark_unicode_classes(original, replacements)
                if block is None:
                    return None
            classes[start:stop] = block
    return classes


def _compile_encoder(compiler: str, directory: Path) -> Path:
    if sys.platform == "win32":
        flags = ["-static", "-static-libgcc"]
        library = directory / "qwen3_split_bpe.dll"
    else:
        flags = _LINUX_COMPILER_FLAGS
        library = directory / "qwen3_split_bpe.so"
    command = [
        compiler,
        # A fresh library is built inside each bake. The hot loops keep their fast paths at -O1.
        *_COMPILER_FLAGS,
        "-shared",
        *flags,
        str(_NATIVE_SOURCE),
        str(_PACK_SOURCE),
        "-o",
        str(library),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=_COMPILER_TIMEOUT)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Could not build the Qwen3 text encoder: {error.stderr.strip()}") from error
    return library


class Qwen3EncoderBuild:
    """Own the speculative compiler processes and the bake-local library they produce."""

    def __init__(self) -> None:
        self._scope = ExitStack()
        self._signal_scope = ExitStack()
        self._jobs: list[subprocess.Popen[bytes]] = []
        self._compiler: str | None = None
        self._directory: Path | None = None
        self._failure: OSError | None = None

    @property
    def started(self) -> bool:
        return self._compiler is not None

    def start(self, compiler: str) -> None:
        """Start both translation units after the small local configuration files match."""
        if sys.platform != "linux" or threading.current_thread() is not threading.main_thread():
            return
        assert self._compiler is None
        self._compiler = compiler
        try:
            self._directory = Path(self._scope.enter_context(tempfile.TemporaryDirectory(prefix="halo-encoder-")))
            if signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
                self._signal_scope.callback(signal.signal, signal.SIGTERM, signal.SIG_DFL)
                signal.signal(signal.SIGTERM, self._terminate)
            for source, target in zip((_NATIVE_SOURCE, _PACK_SOURCE), self._objects(), strict=True):
                self._launch(
                    [compiler, *_COMPILER_FLAGS, *_LINUX_COMPILER_FLAGS, "-c", str(source), "-o", str(target)]
                )
        except OSError as error:
            # A rejected tokenizer can still use the ordinary loader after a speculative compiler failure.
            self._failure = error

    def finish(self) -> Path:
        """Return the built library, or surface compiler failures after the tokenizer passed its guards."""
        if self._failure is not None:
            raise RuntimeError(f"Could not start the native text encoder compiler: {self._failure}") from self._failure
        assert self._compiler is not None and self._directory is not None
        for job in self._jobs:
            self._wait(job)
        library = self._directory / "qwen3_split_bpe.so"
        self._wait(self._launch([self._compiler, "-shared", *map(str, self._objects()), "-o", str(library)]))
        self._signal_scope.close()
        return library

    def close(self) -> None:
        """Stop owned compiler groups before deleting their scratch directory."""
        try:
            for job in self._jobs:
                if job.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(job.pid, signal.SIGKILL)
            for job in self._jobs:
                if job.returncode is None:
                    job.communicate(timeout=5)
        finally:
            self._signal_scope.close()
            self._scope.close()

    def _objects(self) -> tuple[Path, Path]:
        assert self._directory is not None
        return self._directory / "split.o", self._directory / "pack.o"

    def _launch(self, command: list[str]) -> subprocess.Popen[bytes]:
        # Register the process group before delivering an interrupt to the parent.
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
        try:
            job = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
            self._jobs.append(job)
            return job
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)

    def _terminate(self, signum: int, _frame: object) -> None:
        try:
            self.close()
        finally:
            os.kill(os.getpid(), signum)

    @staticmethod
    def _wait(job: subprocess.Popen[bytes]) -> None:
        _, error = job.communicate(timeout=_COMPILER_TIMEOUT)
        if job.returncode:
            raise RuntimeError(f"Could not build the native text encoder: {error.decode(errors='replace').strip()}")


def _native_compiler() -> str | None:
    if sys.platform not in ("linux", "win32") or sys.byteorder != "little" or array("I").itemsize != 4:
        return None
    return shutil.which("gcc") or shutil.which("g++")


@contextmanager
def prepare_qwen3_text(
    tokenizer: transformers.PreTrainedTokenizerBase | LocalQwen3Tokenizer,
    *,
    num_proc: int = 1,
    encoder_build: Qwen3EncoderBuild | None = None,
) -> Iterator[Qwen3TextPlan | None]:
    """Prepare private tokenizer tables and a library for one coordinated map."""
    compiler = _native_compiler()
    snapshot = _supported_snapshot(tokenizer) if compiler else None
    if snapshot is None:
        yield None
        return
    classes = _unicode_classes()
    if classes is None:
        yield None
        return
    classes_hash = hashlib.sha256(classes).hexdigest()
    if classes_hash != _UNICODE_CLASSES_SHA256:
        yield None
        return

    with tempfile.TemporaryDirectory(prefix="halo-qwen3-") as temporary:
        directory = Path(temporary)
        library = (
            encoder_build.finish()
            if encoder_build is not None and encoder_build.started
            else _compile_encoder(compiler, directory)
        )
        source_hash = hashlib.sha256(_NATIVE_SOURCE.read_bytes()).hexdigest()
        build_tables_here = num_proc == 1 or get_start_method() == "fork"
        worker_digests = None
        if not build_tables_here:
            worker_digests = _WorkerDigests(
                hashlib.sha256(snapshot.snapshot).hexdigest(),
                classes_hash,
                hashlib.sha256(library.read_bytes()).hexdigest(),
            )
        plan = Qwen3TextPlan(library, source_hash, snapshot.added_tokens, _EOS_TOKEN_ID, worker_digests)
        try:
            if build_tables_here:
                # Forked workers inherit the immutable native tables. A single worker uses them directly.
                _encoders[plan] = _NativeQwen3(plan, snapshot, classes)
            else:
                (directory / "tokenizer.json").write_bytes(snapshot.snapshot)
                (directory / "classes.bin").write_bytes(classes)
            yield plan
        finally:
            encoder = _encoders.pop(plan, None)
            if encoder is not None:
                # An exception traceback can keep the encoder alive past scratch removal.
                encoder.release()


def _buffer_address(values: array | bytearray) -> int:
    return ctypes.addressof(ctypes.c_char.from_buffer(values))


def _read_verified_worker_artifact(path: Path, expected_digest: str, artifact: str, description: str) -> bytes:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_digest:
        raise RuntimeError(
            f"Could not load the Qwen3 {description} because the worker's {artifact} differs from the verified bytes. "
            "Retry the bake."
        )
    return content


def _read_verified_worker_snapshot(plan: Qwen3TextPlan) -> bytes:
    assert plan.worker_digests is not None
    return _read_verified_worker_artifact(
        plan.library.parent / "tokenizer.json",
        plan.worker_digests.snapshot,
        "tokenizer snapshot",
        "vocabulary and merge ranks",
    )


def _load_verified_windows_library(path: Path, expected_digest: str) -> ctypes.CDLL:
    path = path.resolve(strict=True)
    # LoadLibrary opens the path itself. Deny writes and renames of the image and its path until it is mapped.
    with ExitStack() as locks:
        for component in (*reversed(path.parents[:-1]), path):
            flags = _FILE_FLAG_OPEN_REPARSE_POINT
            access = _winapi.GENERIC_READ
            if component != path:
                flags |= _FILE_FLAG_BACKUP_SEMANTICS
                access = 0
            handle = _winapi.CreateFile(str(component), access, _FILE_SHARE_READ, 0, _winapi.OPEN_EXISTING, flags, 0)
            locks.callback(_winapi.CloseHandle, handle)
            if component.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise RuntimeError("The Qwen3 worker's encoder library path changed before loading. Retry the bake.")
        _read_verified_worker_artifact(path, expected_digest, "encoder library", "encoder library")
        return ctypes.CDLL(str(path))


def _load_verified_linux_library(path: Path, expected_digest: str) -> ctypes.CDLL:
    image = _read_verified_worker_artifact(path, expected_digest, "encoder library", "encoder library")
    fd = os.memfd_create(path.name, os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        with os.fdopen(fd, "wb", closefd=False) as file:
            file.write(image)
        seals = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals)
        library = ctypes.CDLL(f"/proc/self/fd/{fd}")
    except BaseException:
        os.close(fd)
        raise
    # The loader keys libraries by path, so keep this descriptor reserved until unloading.
    library._qwen3_library_fd = fd
    return library


def _release_library(library: ctypes.CDLL) -> None:
    if sys.platform == "win32":
        _ctypes.FreeLibrary(library._handle)
    else:
        try:
            _ctypes.dlclose(library._handle)
        finally:
            fd = vars(library).get("_qwen3_library_fd")
            if fd is not None:
                os.close(fd)


def _release_encoder(library: ctypes.CDLL, handle: int) -> None:
    library.destroy_encoder(handle)
    _release_library(library)


def _bind_library(plan: Qwen3TextPlan) -> ctypes.CDLL:
    if plan.worker_digests is None:
        library = ctypes.CDLL(str(plan.library))
    elif sys.platform == "win32":
        library = _load_verified_windows_library(plan.library, plan.worker_digests.library)
    else:
        library = _load_verified_linux_library(plan.library, plan.worker_digests.library)
    try:
        chars, pointer, count = ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32
        library.build_encoder.argtypes = [chars, count, count, count, chars]
        library.build_encoder.restype = pointer
        library.destroy_encoder.argtypes = [pointer]
        library.destroy_encoder.restype = None
        library.inspect_utf8.argtypes = [pointer, pointer, count, count, chars, pointer]
        library.inspect_utf8.restype = None
        library.encode_batch.argtypes = [
            pointer,
            pointer,
            pointer,
            count,
            chars,
            pointer,
            pointer,
            count,
            count,
            count,
            pointer,
            pointer,
        ]
        library.encode_batch.restype = ctypes.c_int
        library.pack_bfd_ids.argtypes = [pointer, pointer, count, count, pointer, pointer, pointer, pointer]
        library.pack_bfd_ids.restype = ctypes.c_int
    except AttributeError:
        _release_library(library)
        raise
    return library


class _NativeQwen3:
    def __init__(
        self, plan: Qwen3TextPlan, bpe: _SerializedBPE, classes: bytes | bytearray, *, keep_snapshot: bool = True
    ):
        self.plan = plan
        self.snapshot = bpe.snapshot if keep_snapshot else None
        self.normalizer = tokenizers.normalizers.NFC()
        category = unicodedata.ucd_3_2_0.category
        self.unicode32_unassigned = bytes(category(chr(codepoint)) == "Cn" for codepoint in range(0x10000))
        prefixes = {token[:1] for token in plan.added_tokens}
        self.added_token_prefix = next(iter(prefixes)) if len(prefixes) == 1 else None
        self.added_token = re.compile("|".join(map(re.escape, plan.added_tokens)))
        if len(classes) != 0x110000:
            raise RuntimeError("Invalid Qwen3 scratch tokenizer tables")
        library = _bind_library(plan)
        try:
            handle = library.build_encoder(
                bpe.snapshot, bpe.vocabulary_start, bpe.merges_start, bpe.base_size, bytes(classes)
            )
            if not handle:
                raise RuntimeError("Could not load the Qwen3 vocabulary and merge ranks")
        except BaseException:
            _release_library(library)
            raise
        self.library = library
        self.handle = handle
        self.release = weakref.finalize(self, _release_encoder, library, handle)

    @cached_property
    def fallback(self) -> tokenizers.Tokenizer:
        snapshot = self.snapshot if self.snapshot is not None else _read_verified_worker_snapshot(self.plan)
        return tokenizers.Tokenizer.from_str(snapshot.decode())

    def encode(self, texts: pa.ChunkedArray, *, max_tokens: int = 0) -> pa.ChunkedArray:
        return pa.chunked_array(
            [encoded for chunk in texts.chunks if len(chunk) for encoded in self._encode_chunk(chunk, max_tokens)],
            type=pa.list_(pa.int32()),
        )

    def _has_added_token(self, text: str) -> bool:
        prefix = self.added_token_prefix
        return (prefix is None or prefix in text) and self.added_token.search(text) is not None

    def _encode_fallback(self, texts: Iterable[str], max_tokens: int) -> pa.ListArray:
        rows = [self.fallback.encode(text, add_special_tokens=False).ids + [self.plan.eos_token_id] for text in texts]
        if max_tokens:
            rows = [ids[:max_tokens] for ids in rows]
        return pa.array(rows, type=pa.list_(pa.int32()))

    def _normalize(self, text: str, inspection: int) -> str:
        if inspection == _RUST_NFC:
            return self.normalizer.normalize_str(text)
        # Both modern NFC implementations agree for characters already assigned in Unicode 3.2.
        if inspection == _PYTHON_NFC:
            return unicodedata.normalize("NFC", text)
        return text

    def _encode_chunk(self, texts: pa.StringArray | pa.LargeStringArray, max_tokens: int) -> Iterator[pa.ListArray]:
        _, raw_offsets, data = texts.buffers()
        dtype = np.dtype("<i8" if pa.types.is_large_string(texts.type) else "<i4")
        offsets = np.frombuffer(
            raw_offsets, dtype=dtype, count=len(texts) + 1, offset=texts.offset * dtype.itemsize
        ).astype(np.int64, copy=False)
        inspect = bytearray(len(texts))
        prefix = _INSPECT_ALL_PREFIX if self.added_token_prefix is None else ord(self.added_token_prefix)
        self.library.inspect_utf8(
            data.address, offsets.ctypes.data, len(texts), prefix, self.unicode32_unassigned, _buffer_address(inspect)
        )
        first = 0
        capacity = 0
        changes = {}
        bounds = offsets.tolist()
        for row, (begin, end, inspection) in enumerate(zip(bounds[:-1], bounds[1:], inspect, strict=True)):
            size = end - begin + 1  # At most one token per byte, plus EOS.
            text = replacement = None
            fallback = size > _MAX_NATIVE_BYTES
            if inspection or fallback:
                text = codecs.decode(data.slice(begin, size - 1), "utf-8")
                # Added tokens are recognized in the source text before NFC.
                fallback = fallback or self._has_added_token(text)
                if not fallback:
                    normalized = self._normalize(text, inspection)
                    if normalized != text:
                        replacement = normalized.encode()
                        size = len(replacement) + 1
                        fallback = size > _MAX_NATIVE_BYTES
            if row > first and (fallback or capacity + size > _MAX_NATIVE_BYTES):
                yield self._encode_native(data, offsets[first : row + 1], first, changes, capacity, max_tokens)
                first = row
                capacity = 0
                changes = {}
            if fallback:
                yield self._encode_fallback([text], max_tokens)
                first = row + 1
            else:
                if replacement is not None:
                    changes[row] = replacement
                capacity += size
        if capacity:
            yield self._encode_native(data, offsets[first:], first, changes, capacity, max_tokens)

    def _encode_native(
        self,
        data: pa.Buffer,
        input_offsets: np.ndarray,
        first: int,
        changes: dict[int, bytes],
        capacity: int,
        max_tokens: int,
    ) -> pa.ListArray:
        rows = len(input_offsets) - 1
        change_rows = array("I", (row - first for row in changes))
        change_offsets = array("I", itertools.accumulate(map(len, changes.values()), initial=0))
        output = pa.allocate_buffer(4 * capacity)
        offsets = array("I", [0]) * (rows + 1)
        status = self.library.encode_batch(
            self.handle,
            data.address,
            input_offsets.ctypes.data,
            rows,
            b"".join(changes.values()),
            _buffer_address(change_rows) if changes else None,
            _buffer_address(change_offsets),
            len(changes),
            self.plan.eos_token_id,
            max_tokens,
            output.address,
            _buffer_address(offsets),
        )
        if status != 0:
            raise RuntimeError("Native Qwen3 tokenization failed")
        buffer = output.slice(0, 4 * offsets[-1])
        values = pa.Array.from_buffers(pa.int32(), offsets[-1], [None, buffer])
        return pa.Array.from_buffers(pa.list_(pa.int32()), rows, [None, pa.py_buffer(offsets)], children=[values])


def _load_encoder(plan: Qwen3TextPlan) -> _NativeQwen3:
    encoder = _encoders.get(plan)
    if encoder is None:
        assert plan.worker_digests is not None
        bpe = _SerializedBPE.parse(_read_verified_worker_snapshot(plan))
        classes = _read_verified_worker_artifact(
            plan.library.parent / "classes.bin", plan.worker_digests.classes, "class table", "Unicode classes"
        )
        encoder = _encoders[plan] = _NativeQwen3(plan, bpe, classes, keep_snapshot=False)
    return encoder


def _attention_mask(ids: pa.ListArray) -> pa.ListArray:
    count = len(ids.values)
    ones = pa.Array.from_buffers(pa.int8(), count, [None, pa.py_buffer(b"\1" * count)])
    return pa.ListArray.from_arrays(ids.offsets, ones)


def encode_qwen3_ids(texts: pa.ChunkedArray, *, plan: Qwen3TextPlan) -> pa.ChunkedArray:
    """Encode nonempty text without the mask column discarded by packing."""
    return _load_encoder(plan).encode(texts)


def encode_qwen3_ids_for_bfd(texts: pa.ChunkedArray, max_length: int, *, plan: Qwen3TextPlan) -> pa.ChunkedArray:
    """Encode each document through the first max_length IDs, counting EOS if it fits."""
    return _load_encoder(plan).encode(texts, max_tokens=max_length)


def pack_native_bfd(ids: pa.ListArray, max_length: int, *, plan: Qwen3TextPlan) -> pa.Table:
    """Pack one native ID chunk with stable best-fit-decreasing bins and document boundaries."""
    offsets = ids.offsets.to_numpy()
    values = ids.values
    token_buffer = pa.allocate_buffer(4 * int(offsets[-1] - offsets[0]))
    length_buffer = pa.allocate_buffer(4 * len(ids))
    token_ends = np.empty(len(ids) + 1, dtype=np.int32)
    length_ends = np.empty_like(token_ends)
    count = _load_encoder(plan).library.pack_bfd_ids(
        values.buffers()[1].address + 4 * values.offset,
        offsets.ctypes.data,
        len(ids),
        max_length,
        token_buffer.address,
        length_buffer.address,
        token_ends.ctypes.data,
        length_ends.ctypes.data,
    )
    if count < 0:
        raise RuntimeError("Native best-fit-decreasing packing failed")
    columns = []
    for data, ends in ((token_buffer, token_ends), (length_buffer, length_ends)):
        packed_values = pa.Array.from_buffers(pa.int32(), int(ends[count]), [None, data])
        columns.append(pa.ListArray.from_arrays(ends[: count + 1], packed_values))
    return pa.Table.from_arrays(columns, names=["input_ids", "seq_lengths"])


def encode_qwen3_batch(batch: pa.Table, *, plan: Qwen3TextPlan, text_field: str) -> pa.Table:
    """Tokenize valid raw text in order and return the normal prepack IDs and masks."""
    texts = batch.column(text_field)
    valid = pc.fill_null(pc.not_equal(texts, ""), False)
    kept = pc.filter(texts, valid)
    if not len(kept):
        return _TOKEN_SCHEMA.empty_table()
    ids = encode_qwen3_ids(kept, plan=plan)
    masks = pa.chunked_array([_attention_mask(chunk) for chunk in ids.chunks], type=pa.list_(pa.int8()))
    return pa.Table.from_arrays([ids, masks], schema=_TOKEN_SCHEMA)
