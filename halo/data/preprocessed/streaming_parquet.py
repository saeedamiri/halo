"""Encode and pack ordered document groups from a single local Parquet file."""

import functools
import glob
import logging
import os
import shutil
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import trl
from datasets import Dataset, Features
from transformers import PreTrainedTokenizer
from trl.data_utils import _pack_bfd

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.pipeline.text_rows import encode_text_ids
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.native_bfd import NativeBFDResultError, native_bfd_library, pack_native_bfd
from halo.data.preprocessed.native_prefix import NativePrefixEncoder, native_prefix_encoder
from halo.data.preprocessed.packed_arrow import supports_packed_arrow_publication
from halo.data.preprocessed.packed_queue import publish_packed_groups
from halo.data.preprocessed.packed_text import (
    LocalPackedTokenizer,
    build_packed_prefix_backend,
    load_local_packed_tokenizer,
    resolve_packed_backend_state,
)
from halo.data.preprocessed.tokenization import supports_text_batch_config, supports_text_batch_options
from halo.data.sources.paths import data_file_builder, parse_dataset_source
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

_GROUP_BYTES = 16 * 1024 * 1024
_PENDING_BYTES = 96 * 1024 * 1024
_PACK_WORKERS = 10
_PACKED_SCHEMA = Features.from_arrow_schema(
    pa.schema([("input_ids", pa.list_(pa.int32())), ("seq_lengths", pa.list_(pa.int32()))])
).arrow_schema


class _UseDatasetBuilder(Exception):
    """Let the stock loader and packing map handle this input."""


def _resolve_source(source: str, config: PreprocessingConfig) -> tuple[Path, int] | None:
    if (
        not supports_packed_arrow_publication()
        or trl.__version__ != "1.14.2"
        or config.num_shards != 1
        or not config.pack_sequences
        or config.packing_strategy != "bfd"
        or not 0 < 4 * config.max_length * PACK_BATCH_ROWS <= _GROUP_BYTES
    ):
        return None
    workers = min(resolve_map_num_proc(config.num_proc), available_cpu_count())
    if workers < 2:
        return None
    parallelism = os.environ.get("TOKENIZERS_PARALLELISM")
    if parallelism == "false":
        workers = min(workers - 1, _PACK_WORKERS)
    elif parallelism is None and len(os.sched_getaffinity(0)) <= workers and not os.environ.get("RAYON_NUM_THREADS"):
        # A single encoding job uses the backend pool across the inherited CPU affinity.
        workers = 1
    else:
        return None
    kind, _, key = parse_dataset_source(source)
    path = Path(key)
    if kind != "local" or data_file_builder(key) != "parquet" or glob.has_magic(key) or not path.is_file():
        return None
    return path, workers


def load_stream_tokenizer(source: str, config: PreprocessingConfig) -> LocalPackedTokenizer | None:
    """Use a local snapshot only for a stream without frontend overrides or custom code."""
    if config.trust_remote_code or not supports_text_batch_options(config) or _resolve_source(source, config) is None:
        return None
    return load_local_packed_tokenizer(config.model_name_or_path)


def _text_groups(reader: pq.ParquetFile, field: str) -> Iterator[pa.Array]:
    remaining = reader.metadata.num_rows
    index = reader.schema_arrow.get_field_index(field)
    for batch in reader.iter_batches(batch_size=PACK_BATCH_ROWS, use_threads=False):
        if len(batch) != min(remaining, PACK_BATCH_ROWS) or batch.nbytes > _GROUP_BYTES:
            raise _UseDatasetBuilder("Parquet batch boundaries or bytes exceed the stream contract")
        remaining -= len(batch)
        text = batch.column(index)
        del batch
        yield text
        del text
    if remaining:
        raise _UseDatasetBuilder("Parquet row count differs from the decoded data")


def _pack_group(
    text: pa.Array,
    batches: tuple[tuple[int, int], ...] | None,
    *,
    tokenizer,
    config,
    library,
    packed_backend,
    native_encoder: NativePrefixEncoder | None,
) -> pa.Table:
    encode = functools.partial(
        encode_text_ids,
        tokenizer=tokenizer,
        max_length=config.max_length,
        append_eos=config.append_eos,
        truncate=False,
        pack_width=config.max_length,
        packed_backend=packed_backend,
    )
    if native_encoder is not None and batches is not None:
        eos = tokenizer.eos_token_id if config.append_eos else None
        encoded = [
            native_encoder.encode(text.slice(start, end - start), config.max_length, eos, encode)
            for start, end in batches
        ]
        ids = encoded[0] if len(encoded) == 1 else pa.concat_arrays(encoded)
    else:
        docs = text.to_pylist()
        if batches is None or len(batches) == 1:
            ids = encode(docs)
        else:
            ids = pa.concat_arrays([encode(docs[start:end]) for start, end in batches])
    if len(ids) != len(text):
        # Stock starts each BFD group after filtering, so the raw batch boundaries no longer apply.
        raise _UseDatasetBuilder("rejected raw documents change the BFD group boundaries")
    if library is None:
        table = _pack_bfd(pa.table({"input_ids": ids}), config.max_length)
    else:
        table = pack_native_bfd(ids, config.max_length, library)
    if not table.schema.equals(_PACKED_SCHEMA):
        raise _UseDatasetBuilder("packed Arrow schema differs from the saved dataset schema")
    return table


def _write_stream(
    groups: Iterator[pa.Array],
    path: Path,
    workers: int,
    tokenizer,
    config,
    library,
    packed_backend,
    *,
    bounded_admission: bool,
    native_encoder: NativePrefixEncoder | None,
) -> None:
    window = max(2, 2 * workers)
    pack = functools.partial(
        _pack_group,
        tokenizer=tokenizer,
        config=config,
        library=library,
        packed_backend=packed_backend,
        native_encoder=native_encoder,
    )
    with (
        pa.OSFile(str(path), "wb") as stream,
        pa.ipc.new_stream(stream, _PACKED_SCHEMA) as writer,
        ThreadPoolExecutor(max_workers=workers, thread_name_prefix="halo-parquet-pack") as pool,
    ):
        if bounded_admission:
            publish_packed_groups(
                groups,
                pool,
                pack,
                writer.write_table,
                window=window,
                width=config.max_length,
                append_eos=config.append_eos,
            )
            return

        pending = deque()
        pending_bytes = 0
        output_bytes = 4 * PACK_BATCH_ROWS * config.max_length

        def finish_oldest() -> None:
            nonlocal pending_bytes
            future, size = pending.popleft()
            writer.write_table(future.result())
            pending_bytes -= size

        try:
            for text in groups:
                # Arrow owns each immutable group while the worker runs. No copy to a temporary IPC input is needed.
                size = text.nbytes + output_bytes
                while pending and (len(pending) >= window or pending_bytes + size > _PENDING_BYTES):
                    finish_oldest()
                pending.append((pool.submit(pack, text, None), size))
                pending_bytes += size
            while pending:
                finish_oldest()
        finally:
            for future, _ in pending:
                future.cancel()


def stream_packed_parquet(
    source: str,
    tokenizer: PreTrainedTokenizer | LocalPackedTokenizer,
    config: PreprocessingConfig,
    staged: str,
    scratch: str,
) -> Dataset | None:
    """Build the unpublished packed train stream or return control to the stock dataset loader."""
    resolved = _resolve_source(source, config)
    if resolved is None:
        return None
    if isinstance(tokenizer, LocalPackedTokenizer):
        if config.trust_remote_code or not supports_text_batch_options(config):
            return None
    elif not supports_text_batch_config(config, tokenizer):
        return None
    path, workers = resolved
    folder = Path(staged) / "train"
    output = folder / "packed.arrow"
    try:
        with pq.ParquetFile(path) as reader:
            schema = reader.schema_arrow
            names = set(schema.names)
            if (
                not reader.metadata.num_rows
                or len(names) != len(schema)
                or config.text_field not in names
                or names.intersection((*VLM_IMAGE_COLUMNS, "input_ids", "attention_mask"))
                or schema.metadata
                or any(
                    not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)) for field in schema
                )
            ):
                return None
            folder.mkdir(parents=True)
            shutil.rmtree(scratch, ignore_errors=True)
            Path(scratch).mkdir(parents=True, exist_ok=True)
            with ExitStack() as packer, ExitStack() as prefix:
                backend_state = resolve_packed_backend_state(tokenizer)
                # Launch both compilers before the tokenizer binding takes the interpreter lock.
                with ThreadPoolExecutor(max_workers=1) as setup:
                    native = None
                    if backend_state is not None:
                        native = setup.submit(
                            prefix.enter_context, native_prefix_encoder(backend_state, Path(scratch))
                        )
                    library = packer.enter_context(native_bfd_library(Path(scratch)))
                    packed_backend = None
                    if backend_state is not None:
                        packed_backend = build_packed_prefix_backend(backend_state, config.max_length)
                    native_encoder = native.result() if native is not None else None
                bounded_admission = packed_backend is not None and library is not None
                if not bounded_admission:
                    native_encoder = None
                del backend_state
                if native_encoder is not None:
                    logger.info("Using native prefix encoding for packed Parquet")
                logger.info(
                    "Streaming local Parquet with %d packing workers and %s BFD",
                    workers,
                    "native" if library else "Arrow",
                )
                _write_stream(
                    _text_groups(reader, config.text_field),
                    output,
                    workers,
                    tokenizer,
                    config,
                    library,
                    packed_backend,
                    bounded_admission=bounded_admission,
                    native_encoder=native_encoder,
                )
            result = Dataset.from_file(str(output))
            report_rejected_rows(reader.metadata.num_rows, reader.metadata.num_rows, "raw-text tokenization")
            return result
    except (
        _UseDatasetBuilder,
        NativeBFDResultError,
        pa.ArrowException,
        OverflowError,
        TypeError,
        ValueError,
        OSError,
    ) as exc:
        logger.info("Using the dataset loader for %s (%s)", path, exc)
        if output.exists():
            shutil.rmtree(folder)
        elif folder.is_dir():
            folder.rmdir()
        return None
