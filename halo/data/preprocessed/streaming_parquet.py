"""Feed local Parquet document batches to the offline native tokenizer and packer."""

import glob
import logging
import multiprocessing
import shutil
import sys
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
from itertools import chain, repeat
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset, Features, concatenate_datasets
from multiprocess import get_start_method

from halo.data.pipeline.coordinated_map import (
    PACK_BATCH_ROWS,
    pack_arrow_batch,
    resolve_map_num_proc,
    run_load_rank_first,
    scratch_dataset_maps,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.packed_arrow import supports_packed_arrow_publication
from halo.data.preprocessed.parquet_snappy import UnsupportedSnappyPages, snappy_batches
from halo.data.preprocessed.qwen3_native import (
    LocalQwen3Tokenizer,
    Qwen3EncoderBuild,
    Qwen3TextPlan,
    encode_qwen3_ids,
    encode_qwen3_ids_for_bfd,
    pack_native_bfd,
    prepare_qwen3_text,
)
from halo.data.sources.paths import data_file_builder, parse_dataset_source
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.hardware import available_cpu_count
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

_PENDING_INPUT_BYTES = 192 * 1024 * 1024
_MAX_PACK_WORKERS = 10
_PACKED_SCHEMA = Features.from_arrow_schema(
    pa.schema([("input_ids", pa.list_(pa.int32())), ("seq_lengths", pa.list_(pa.int32()))])
).arrow_schema
# IPC stream continuation marker followed by the zero-length end message.
_STREAM_END = b"\xff\xff\xff\xff\0\0\0\0"

_output_order = None


class _UseDatasetBuilder(Exception):
    """The standard path must load the source and decide how to handle it."""


def _raw_batches(source: pq.ParquetFile) -> Iterator[pa.RecordBatch]:
    """Validate the all-column decode and the packer's boundaries before handing over the text."""
    remaining = source.metadata.num_rows
    try:
        # A single reader walks all row groups once, including a large single group.
        for batch in source.iter_batches(batch_size=PACK_BATCH_ROWS, use_threads=False):
            if len(batch) != min(remaining, PACK_BATCH_ROWS):
                raise _UseDatasetBuilder
            remaining -= len(batch)
            yield batch
    except (OSError, pa.ArrowException) as exc:
        raise _UseDatasetBuilder from exc
    if remaining:
        raise _UseDatasetBuilder


def _set_output_order(turns, aborted):
    global _output_order
    _output_order = (turns, aborted)


def _stage_raw_batch(raw: Path, projected: pa.RecordBatch) -> None:
    with pa.OSFile(str(raw), "wb") as stream, pa.ipc.new_stream(stream, projected.schema) as writer:
        writer.write_batch(projected)


def _pack_into_shard(raw: Path, shard: Path, slot: int, plan: Qwen3TextPlan, config: PreprocessingConfig) -> None:
    turns, aborted = _output_order
    if aborted.value:
        return
    width = config.max_length
    native_bfd = config.packing_strategy == "bfd" and 0 < width < 2**31
    with pa.memory_map(str(raw)) as stream, pa.ipc.open_stream(stream) as reader:
        text = pa.chunked_array([reader.read_next_batch().column(0)])
        ids = encode_qwen3_ids_for_bfd(text, width, plan=plan) if native_bfd else encode_qwen3_ids(text, plan=plan)
    if native_bfd and ids.num_chunks == 1:
        table = pack_native_bfd(ids.chunk(0), width, plan=plan)
    else:
        table = pack_arrow_batch(pa.table({"input_ids": ids}), width, config.packing_strategy)
    if not table.schema.equals(_PACKED_SCHEMA):
        raise RuntimeError("Packed Parquet batch has a different schema from its output stream")
    turns[slot].acquire()
    if not aborted.value:
        with shard.open("ab") as stream:
            for batch in table.to_batches():
                stream.write(batch.serialize())


def _write_shards(
    source: pq.ParquetFile,
    plan: Qwen3TextPlan,
    config: PreprocessingConfig,
    scratch: Path,
    workers: int,
    batch_count: int,
    shard_count: int,
    output: Path,
    *,
    batches: Iterator[pa.RecordBatch] | None = None,
) -> Dataset:
    """Pack concurrently and append each batch once to its ordered Arrow stream."""
    paths = [output / f"packed_{index:05d}_of_{shard_count:05d}.arrow" for index in range(shard_count)]
    header = _PACKED_SCHEMA.serialize()
    for path in paths:
        with path.open("wb") as stream:
            stream.write(header)
    per_shard, remainder = divmod(batch_count, shard_count)
    destinations = chain.from_iterable(repeat(path, per_shard + (i < remainder)) for i, path in enumerate(paths))

    context = multiprocessing.get_context("fork")
    window = 2 * workers
    turns = tuple(context.Semaphore(0) for _ in range(window))
    aborted = context.RawValue("b", False)
    pool = ProcessPoolExecutor(
        max_workers=min(workers, _MAX_PACK_WORKERS),
        mp_context=context,
        initializer=_set_output_order,
        initargs=(turns, aborted),
    )
    pending = {}
    free_slots = list(range(window))
    pending_bytes = 0
    previous_path = previous = None
    writer = staged = None
    overlap = sys.implementation.name == "cpython" and workers > 1 and batch_count > 2
    text_index = source.schema_arrow.get_field_index(config.text_field)

    def finish_batches() -> None:
        nonlocal pending_bytes
        for future in wait(pending, return_when=FIRST_COMPLETED).done:
            raw, size, slot = pending.pop(future)
            future.result()
            raw.unlink()
            pending_bytes -= size
            free_slots.append(slot)

    def stage_and_submit(raw, projected, path, slot, predecessor):
        _stage_raw_batch(raw, projected)
        turn = turns[slot]
        if predecessor is None:
            turn.release()
        else:
            predecessor.add_done_callback(lambda _: turn.release())
        return pool.submit(_pack_into_shard, raw, path, slot, plan, config)

    def collect_staged() -> None:
        nonlocal staged, previous
        if staged is not None:
            future, raw, size, slot = staged
            previous = future.result()
            pending[previous] = (raw, size, slot)
            staged = None

    try:
        for index, batch in enumerate(_raw_batches(source) if batches is None else batches):
            # The decoder can read across one staged write. The writer submits the
            # worker immediately after the IPC stream closes.
            collect_staged()
            path = next(destinations, None)
            if path is None:
                raise _UseDatasetBuilder
            text = batch.column(text_index)
            # The stock pack groups are aligned after rejection. Use its normal path if any row needs rejection.
            if text.null_count or pc.any(pc.equal(text, "")).as_py():
                raise _UseDatasetBuilder
            raw = scratch / f"input-{index}.arrow"
            projected = batch.select([text_index]).replace_schema_metadata(None)
            size = projected.nbytes
            # One unusually large document group can run alone without enlarging the overlap window.
            while pending and (not free_slots or pending_bytes + size > _PENDING_INPUT_BYTES):
                finish_batches()
            slot = free_slots.pop()
            pending_bytes += size
            predecessor = previous if path == previous_path else None
            if writer is None:
                previous = stage_and_submit(raw, projected, path, slot, predecessor)
                pending[previous] = (raw, size, slot)
                if overlap:
                    # The first submission starts all CPython fork workers before the writer starts a thread.
                    writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="halo-parquet-ipc")
            else:
                future = writer.submit(stage_and_submit, raw, projected, path, slot, predecessor)
                staged = (future, raw, size, slot)
            previous_path = path
        collect_staged()
        while pending:
            finish_batches()
    except (_UseDatasetBuilder, UnsupportedSnappyPages):
        collect_staged()
        raise
    finally:
        aborted.value = True
        for turn in turns:
            turn.release()
        if writer is not None:
            writer.shutdown(wait=True, cancel_futures=True)
        pool.shutdown(wait=True, cancel_futures=True)
    if next(destinations, None) is not None:
        raise _UseDatasetBuilder
    for path in paths:
        with path.open("ab") as stream:
            stream.write(_STREAM_END)
    return concatenate_datasets([Dataset.from_file(str(path)) for path in paths])


def _supports_schema(source: pq.ParquetFile, config: PreprocessingConfig) -> bool:
    schema = source.schema_arrow
    names = set(schema.names)
    if (
        not source.metadata.num_rows
        or len(names) != len(schema)
        or config.text_field not in names
        or names.intersection((*VLM_IMAGE_COLUMNS, "input_ids", "attention_mask"))
    ):
        return False
    text = schema.field(config.text_field).type
    return (pa.types.is_string(text) or pa.types.is_large_string(text)) and schema.equals(
        Features.from_arrow_schema(schema).arrow_schema
    )


def resolve_local_packed_parquet(source: str, config: PreprocessingConfig) -> tuple[str, int, int] | None:
    """Resolve a candidate path, configured width and worker count for local stream packing."""
    width = resolve_map_num_proc(config.num_proc)
    if not supports_packed_arrow_publication() or width < 2 or get_global_world_size() != 1:
        return None
    if get_start_method() != "fork" or multiprocessing.get_start_method() != "fork":
        return None
    workers = min(width, available_cpu_count() - 1)  # One core for the Arrow reader.
    if workers < 1:
        return None
    kind, _, key = parse_dataset_source(source)
    if kind != "local" or data_file_builder(key) != "parquet" or glob.has_magic(key) or not Path(key).is_file():
        return None
    return key, width, workers


def stream_packed_parquet(
    source: str,
    tokenizer: LocalQwen3Tokenizer,
    config: PreprocessingConfig,
    output_dir: str,
    scratch: Path,
    *,
    encoder_build: Qwen3EncoderBuild | None = None,
) -> Dataset | None:
    """Pack ordered row batches from a single local file or let the caller use the standard loader."""
    resolved = resolve_local_packed_parquet(source, config)
    if resolved is None:
        return None
    key, width, workers = resolved
    with ExitStack() as stack:
        try:
            mapped = stack.enter_context(pa.memory_map(key))
            reader = stack.enter_context(pq.ParquetFile(mapped))
        except (OSError, pa.ArrowException):
            return None
        try:
            supported = _supports_schema(reader, config)
        except (ValueError, TypeError, pa.ArrowException):
            return None
        if not supported:
            return None
        batches = (reader.metadata.num_rows + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS
        shutil.rmtree(scratch, ignore_errors=True)
        with (
            scratch_dataset_maps(str(scratch)),
            prepare_qwen3_text(tokenizer, num_proc=width, encoder_build=encoder_build) as plan,
        ):
            if plan is None:
                return None
            output = Path(output_dir) / "train"
            output.mkdir(parents=True)
            logger.info("Streaming local Parquet batches through native Qwen3 tokenization and packing: %s", key)

            def pack_source() -> Dataset | None:
                pack_workers = min(workers, batches)
                shard_count = min(width, batches)
                parallel = (
                    sys.implementation.name == "cpython"
                    and pack_workers > 1
                    and batches > 2
                    and available_cpu_count() >= min(pack_workers, _MAX_PACK_WORKERS) + 4
                )
                try:
                    if parallel:
                        text_index = reader.schema_arrow.get_field_index(config.text_field)
                        started = False
                        try:
                            with closing(snappy_batches(mapped, reader, text_index, PACK_BATCH_ROWS)) as decoded:
                                first = next(decoded)
                                started = True
                                packed = _write_shards(
                                    reader,
                                    plan,
                                    config,
                                    scratch,
                                    pack_workers,
                                    batches,
                                    shard_count,
                                    output,
                                    batches=chain((first,), decoded),
                                )
                            logger.info("Decoded local Parquet text with two Snappy lanes: %s", key)
                            return packed
                        except UnsupportedSnappyPages as exc:
                            logger.debug("Using ordinary Parquet decoding for %s: %s", key, exc)
                            if started:
                                shutil.rmtree(output)
                                output.mkdir()
                    return _write_shards(reader, plan, config, scratch, pack_workers, batches, shard_count, output)
                except _UseDatasetBuilder:
                    shutil.rmtree(output)
                    return None

            return run_load_rank_first(pack_source, "streaming and packing the train split")
