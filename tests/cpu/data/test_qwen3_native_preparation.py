#!/usr/bin/env python
"""Parity of the native Qwen byte-level path with the ordinary text bake."""

import hashlib
import itertools
import json
import logging
import multiprocessing
import re
import shutil
import sys
import threading
import unicodedata
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tokenizers
from datasets import Dataset, DatasetDict, Features, List, Value, load_from_disk
from datasets.exceptions import DatasetGenerationError
from multiprocess import get_start_method, set_start_method
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from transformers import AutoTokenizer
from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer

from halo.data.pipeline.coordinated_map import pack_arrow_batch
from halo.data.pipeline.map_cache_key import rank_stable_dataset_id
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import parquet_snappy, prepare_dataset_tool, qwen3_native, streaming_parquet, tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig, load_preprocessed_metadata
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset

_TEXT_FEATURES = Features({"input_ids": List(Value("int32")), "attention_mask": List(Value("int8"))})
_NATIVE_LOG = "Using native Qwen3 text tokenization for the"


@pytest.fixture
def qwen_tokenizer(monkeypatch, tmp_path, request):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    vocab = {symbol: index for index, symbol in enumerate(sorted(ByteLevel.alphabet()))}
    merges = [("a", "b"), ("ab", "a"), ("b", "b"), ("\u0120", "a")]
    merges.extend(getattr(request, "param", ()))
    for left, right in merges:
        vocab[left + right] = len(vocab)
    tokenizer = Qwen2Tokenizer(
        vocab=vocab, merges=merges, eos_token="<|im_end|>", additional_special_tokens=["<think>"]
    )
    snapshot = tokenizer.backend_tokenizer.to_str()
    # Keep the real live-state check on a tokenizer built without Hub access.
    monkeypatch.setattr(qwen3_native, "_LIVE_TOKENIZER_SHA256", hashlib.sha256(snapshot.encode()).hexdigest())
    monkeypatch.setattr(qwen3_native, "_EOS_TOKEN_ID", tokenizer.eos_token_id)
    return tokenizer


def _require_compiler():
    if not (shutil.which("gcc") or shutil.which("g++")):
        pytest.skip("The native Qwen3 preparation tests require a GCC compiler")


def _source(texts, fingerprint):
    return Dataset(
        pa.table({"body": pa.array(texts, type=pa.string()), "labels": [17] * len(texts)}),
        fingerprint=fingerprint,
    )


def _config(num_proc=1):
    return PreprocessingConfig(
        model_name_or_path="local/qwen",
        mode="text",
        text_field="body",
        max_length=32,
        pack_sequences=True,
        num_proc=num_proc,
    )


def _stock_rows(source, tokenizer, config):
    encode = build_text_row_processor(
        tokenizer,
        config.max_length,
        text_field=config.text_field,
        append_eos=config.append_eos,
        truncate=not config.pack_sequences,
    )
    return [encode(row) for row in source if row[config.text_field]]


@pytest.mark.parametrize("arrow_type", [pa.string(), pa.large_string()])
def test_native_arrow_buffers_preserve_text_and_skip_ascii_normalization(qwen_tokenizer, monkeypatch, arrow_type):
    _require_compiler()
    texts = ["ab a b\0", "z" * 80, "e\u0301b", "aa<think>?", "x<y", "\u1d2c??", "ba" * 14, "b aba"]
    expected = [row["input_ids"] for row in _stock_rows(_source(texts, "buffer-input"), qwen_tokenizer, _config())]
    chunked = pa.chunked_array(
        [
            pa.array(["ignored<", *texts[:5], "ignored"], type=arrow_type).slice(1, 5),
            pa.array(["ignored?", *texts[5:]], type=arrow_type).slice(1),
        ],
    )
    monkeypatch.setattr(qwen3_native, "_MAX_NATIVE_BYTES", 32)
    normalize = qwen3_native._NativeQwen3._normalize
    decoded = []

    def observe(encoder, text, inspection):
        decoded.append(text)
        return normalize(encoder, text, inspection)

    monkeypatch.setattr(qwen3_native._NativeQwen3, "_normalize", observe)
    with qwen3_native.prepare_qwen3_text(qwen_tokenizer) as plan:
        assert plan is not None
        encoded = qwen3_native.encode_qwen3_ids(chunked, plan=plan)
    assert encoded.to_pylist() == expected
    assert texts[0] not in decoded, "ASCII Arrow input entered Python normalization"
    assert texts[2] in decoded


def test_bfd_prefixes_preserve_crossing_pieces_eos_and_fallback_chunks(qwen_tokenizer, monkeypatch):
    _require_compiler()
    texts = ["ab", "ab ab", "z" * 40 + " suffix", "ab ab e\u0301", "ab ab <think>", "z" * 160, "b"]
    column = pa.chunked_array([pa.array(["ignored", *texts], type=pa.large_string()).slice(1)])
    stock_ids = [row["input_ids"] for row in _stock_rows(_source(texts, "prefix-input"), qwen_tokenizer, _config())]
    monkeypatch.setattr(qwen3_native, "_MAX_NATIVE_BYTES", 128)
    with qwen3_native.prepare_qwen3_text(qwen_tokenizer) as plan:
        assert plan is not None
        full = qwen3_native.encode_qwen3_ids(column, plan=plan)
        assert full.to_pylist() == stock_ids
        assert qwen3_native.encode_qwen3_ids_for_bfd(column, 2**31 - 1, plan=plan).equals(full)
        for width in (1, 2, 3, 32):
            prefixes = qwen3_native.encode_qwen3_ids_for_bfd(column, width, plan=plan)
            assert prefixes.num_chunks == full.num_chunks > 1
            assert prefixes.to_pylist() == [ids[:width] for ids in stock_ids]
            assert pack_arrow_batch(pa.table({"input_ids": prefixes}), width, "bfd").equals(
                pack_arrow_batch(pa.table({"input_ids": full}), width, "bfd")
            )


@pytest.mark.parametrize("suffix", [b"\xff", b"\xed\xa0\x80", b"\xf0\x90\x80", b"\xc0\xaf", b"\xf4\x90\x80\x80"])
@pytest.mark.parametrize("prefix", [b"ab ", "ab <later \U00011347 ".encode()])
def test_bfd_prefix_validates_utf8_after_width(qwen_tokenizer, prefix, suffix):
    _require_compiler()
    # Arrow can present a UTF-8-typed buffer without validating its contents.
    raw = prefix + suffix
    with pytest.raises(UnicodeDecodeError) as expected:
        raw.decode()
    invalid = pa.chunked_array([pa.array([raw]).view(pa.string())])
    with qwen3_native.prepare_qwen3_text(qwen_tokenizer) as plan:
        assert plan is not None
        with pytest.raises(UnicodeDecodeError) as actual:
            qwen3_native.encode_qwen3_ids_for_bfd(invalid, 1, plan=plan)
    assert (actual.value.start, actual.value.end, actual.value.reason) == (
        expected.value.start,
        expected.value.end,
        expected.value.reason,
    )


def test_native_inspection_matches_the_previous_repertoire_for_every_scalar(qwen_tokenizer):
    _require_compiler()
    ranges = [r"\U00010000-\U0010ffff"]
    category = unicodedata.ucd_3_2_0.category
    for unassigned, run in itertools.groupby(range(0x10000), key=lambda codepoint: category(chr(codepoint)) == "Cn"):
        if unassigned:
            block = list(run)
            start = rf"\u{block[0]:04x}"
            ranges.append(start if len(block) == 1 else rf"{start}-\u{block[-1]:04x}")
    later = re.compile(f"[{''.join(ranges)}]")
    scalars = "".join(map(chr, itertools.chain(range(0xD800), range(0xE000, 0x110000))))
    # Give each scalar a preceding ASCII prefix and a suffix so the word and tail scans both run.
    column = pa.array(("prefix< " + character + " tail" for character in scalars), type=pa.large_string())
    _, raw_offsets, data = column.buffers()
    offsets = np.frombuffer(raw_offsets, dtype="<i8")
    inspection = bytearray(len(column))
    with qwen3_native.prepare_qwen3_text(qwen_tokenizer) as plan:
        assert plan is not None
        encoder = qwen3_native._encoders[plan]
        encoder.library.inspect_utf8(
            data.address,
            offsets.ctypes.data,
            len(column),
            ord("<"),
            encoder.unicode32_unassigned,
            qwen3_native._buffer_address(inspection),
        )
    expected = bytes(1 if character.isascii() else 3 if later.search(character) else 2 for character in scalars)
    assert inspection == expected


def test_input_inspection_preserves_added_tokens_before_normalization(qwen_tokenizer, monkeypatch):
    _require_compiler()
    added = "o\u0308"
    qwen_tokenizer.add_special_tokens({"additional_special_tokens": [added, "<think>"]})
    snapshot = qwen_tokenizer.backend_tokenizer.to_str()
    monkeypatch.setattr(qwen3_native, "_LIVE_TOKENIZER_SHA256", hashlib.sha256(snapshot.encode()).hexdigest())
    old_bmp, late_bmp, supplementary = "Cafe\u0301", "\u1b06", "\U0002f868"
    documents = [old_bmp, late_bmp, supplementary, added + supplementary, "an < ASCII row", "ascii"]
    stock = [row["input_ids"] for row in _stock_rows(_source(documents, "inspect-routes"), qwen_tokenizer, _config())]
    source = pa.chunked_array([pa.array(documents)])
    python_calls, rust_calls, fallback_rows = [], [], []
    with qwen3_native.prepare_qwen3_text(qwen_tokenizer) as plan:
        assert plan is not None
        encoder = qwen3_native._encoders[plan]
        python_nfc = unicodedata.normalize
        rust_nfc = encoder.normalizer.normalize_str
        fallback = encoder._encode_fallback

        def observe_python(form, text):
            python_calls.append(text)
            return python_nfc(form, text)

        def observe_rust(text):
            rust_calls.append(text)
            return rust_nfc(text)

        def observe_fallback(texts, max_tokens):
            fallback_rows.extend(texts)
            return fallback(texts, max_tokens)

        monkeypatch.setattr(unicodedata, "normalize", observe_python)
        monkeypatch.setattr(encoder, "normalizer", SimpleNamespace(normalize_str=observe_rust))
        monkeypatch.setattr(encoder, "_encode_fallback", observe_fallback)
        actual = qwen3_native.encode_qwen3_ids_for_bfd(source, 3, plan=plan)
    assert actual.to_pylist() == [ids[:3] for ids in stock]
    assert python_calls == [old_bmp]
    assert rust_calls == [late_bmp, supplementary]
    assert fallback_rows == [added + supplementary]


def test_native_bfd_preserves_equal_space_ties_and_sliced_offsets(qwen_tokenizer):
    _require_compiler()
    # Equal-sized bins take equal-sized rows in FIFO order. The first row is truncated.
    offsets = [0, 3, 18, 24, 30, 36, 40, 44, 48, 49, 50, 51, 53]
    values = pa.array(range(58), type=pa.int32()).slice(5)
    ids = pa.ListArray.from_arrays(offsets, values).slice(1, len(offsets) - 3)
    expected = pack_arrow_batch(pa.table({"input_ids": ids}), 10, "bfd")
    with qwen3_native.prepare_qwen3_text(qwen_tokenizer) as plan:
        assert plan is not None
        packed = qwen3_native.pack_native_bfd(ids, 10, plan=plan)
    assert packed.equals(expected)
    assert packed["seq_lengths"].to_pylist() == [[10], [6, 4], [6, 4], [6, 4], [1, 1, 1]]


def _remove_scratch_merges(path):
    state = json.loads(path.read_bytes())
    assert state["model"]["merges"]
    state["model"]["merges"] = []
    path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def local_qwen_files(qwen_tokenizer, tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
    qwen_tokenizer.save_pretrained(model)
    files = (model / name for name in ("config.json", "tokenizer_config.json", "tokenizer.json"))
    hashes = tuple((path.name, hashlib.sha256(path.read_bytes()).hexdigest()) for path in files)
    monkeypatch.setattr(qwen3_native, "_LOCAL_TOKENIZER_FILES", hashes)
    return model


def test_local_qwen_bake_reads_verified_tokenizer_without_constructing_stock(
    qwen_tokenizer, local_qwen_files, tmp_path, monkeypatch
):
    _require_compiler()
    source = _source(["ab aba", "<think>e\u0301", None, "a" * 45], "local-qwen-native")
    data = tmp_path / "source"
    source.save_to_disk(data)
    output = tmp_path / "prepared"
    config = replace(_config(), model_name_or_path=str(local_qwen_files))
    expected = preprocess_dataset(source, qwen_tokenizer, config)

    def reject_stock(*args):
        raise AssertionError("the verified native bake constructed the stock tokenizer")

    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", reject_stock)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(data), output=str(output))
    prepare_dataset_tool.run_dataset_preparation(args, config)
    saved = load_from_disk(output)["train"]
    assert saved.features == expected["train"].features
    assert list(saved) == list(expected["train"])
    metadata = load_preprocessed_metadata(str(output))
    assert metadata == replace(expected["metadata"], created_at=metadata.created_at)


@pytest.mark.skipif(sys.platform != "linux" or datasets.__version__ != "5.0.1", reason="Linux Arrow publication")
@pytest.mark.parametrize("parquet", [False, True])
@pytest.mark.parametrize(
    "strategy, rejects_rows", [("bfd", False), ("bfd_split", False), ("wrapped", False), ("bfd", True)]
)
def test_local_workers_publish_complete_packed_streams(
    strategy,
    rejects_rows,
    parquet,
    qwen_tokenizer,
    local_qwen_files,
    tmp_path,
    monkeypatch,
    caplog,
):
    _require_compiler()
    monkeypatch.delenv("HALO_DATASET_NUM_PROC", raising=False)
    texts = [f"{index} ab" + ("b" * (index % 79)) for index in range(2231)]
    texts[999:1002] = ["e\u0301\0ab", "<think>aba", " " * 41]
    if rejects_rows:
        texts[1002:1004] = [None, ""]
    source = _source(texts, "packed-worker-streams")
    if parquet:
        data = tmp_path / "source.parquet"
        pq.write_table(source.data.table, data, row_group_size=317)
    else:
        data = tmp_path / "source"
        source.save_to_disk(data)
    output = tmp_path / "prepared"
    config = replace(_config(num_proc=2), model_name_or_path=str(local_qwen_files), packing_strategy=strategy)
    expected = preprocess_dataset(source, qwen_tokenizer, config)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(data), output=str(output))
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed")
    loads = []
    load_input = prepare_dataset_tool.load_input_dataset

    def load_standard_input(args):
        loads.append(args.input)
        return load_input(args)

    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", load_standard_input)

    if parquet and not rejects_rows:
        memory_map = pa.memory_map

        def map_source_or_published_stream(path, *args, **kwargs):
            file = Path(path)
            if file.parent.name.startswith("prepare-dataset-"):
                assert file.name.startswith("input-"), "Parquet bake reread packed IPC from input scratch"
            return memory_map(path, *args, **kwargs)

        monkeypatch.setattr(pa, "memory_map", map_source_or_published_stream)

    prepare_dataset_tool.run_dataset_preparation(args, config)

    saved = load_from_disk(output)["train"]
    fused = "Using native Qwen3 text tokenization and packing for the train split" in caplog.text
    streamed = "Streaming local Parquet batches through native Qwen3 tokenization and packing" in caplog.text
    if parquet:
        assert streamed, "local Parquet bake did not start native packing before materializing the source"
        assert not fused
    else:
        assert fused is not rejects_rows
    assert loads == ([str(data)] if rejects_rows or not parquet else [])
    assert len(saved.cache_files) == (1 if rejects_rows else 2)
    assert saved.features == expected["train"].features
    assert saved[:] == expected["train"][:]
    metadata = load_preprocessed_metadata(str(output))
    assert metadata == replace(expected["metadata"], created_at=metadata.created_at)

    if strategy == "bfd" and not rejects_rows:
        load_streams = Dataset.load_from_disk

        def fail_staged_readback(path, *args, **kwargs):
            if Path(path).parent.name == "prepared.halo-staging":
                raise OSError("staged stream cannot be read")
            return load_streams(path, *args, **kwargs)

        monkeypatch.setattr(Dataset, "load_from_disk", staticmethod(fail_staged_readback))
        with pytest.raises(OSError, match="staged stream cannot be read"):
            prepare_dataset_tool.run_dataset_preparation(replace(args, overwrite=True), config)
        assert not output.with_name("prepared.halo-staging").exists()
        assert load_from_disk(output)["train"][:] == expected["train"][:]
        assert load_preprocessed_metadata(str(output)) == metadata


@pytest.mark.skipif(sys.platform != "linux" or datasets.__version__ != "5.0.1", reason="Linux Arrow publication")
def test_streaming_bfd_packs_single_chunks_without_arrow_assembly(
    qwen_tokenizer, local_qwen_files, tmp_path, monkeypatch
):
    _require_compiler()
    monkeypatch.delenv("HALO_DATASET_NUM_PROC", raising=False)
    texts = [f"{index} " + "aba" * (index % 53) for index in range(1500)]
    table = pa.table({"body": texts})
    config = replace(_config(num_proc=2), model_name_or_path=str(local_qwen_files))
    expected = preprocess_dataset(Dataset(table), qwen_tokenizer, config)["train"]
    path = tmp_path / "source.parquet"
    pq.write_table(table, path)
    output = tmp_path / "prepared"

    def reject_arrow_assembly(*args, **kwargs):
        raise AssertionError("A single native ID chunk entered the Arrow packer")

    monkeypatch.setattr(streaming_parquet, "pack_arrow_batch", reject_arrow_assembly)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(path), output=str(output))
    prepare_dataset_tool.run_dataset_preparation(args, config)
    saved = load_from_disk(output)["train"]
    assert saved.features == expected.features
    assert saved[:] == expected[:]


@pytest.mark.skipif(sys.platform != "linux" or datasets.__version__ != "5.0.1", reason="Linux Arrow publication")
@pytest.mark.parametrize("width, workers, slots, rows", [(2, 2, 4, 1500), (16, 10, 30, 16007)])
def test_streaming_parquet_caps_only_the_packing_executor(
    width,
    workers,
    slots,
    rows,
    qwen_tokenizer,
    local_qwen_files,
    tmp_path,
    monkeypatch,
):
    _require_compiler()
    monkeypatch.delenv("HALO_DATASET_NUM_PROC", raising=False)
    monkeypatch.setattr(streaming_parquet, "available_cpu_count", lambda: 16)
    monkeypatch.setattr(streaming_parquet, "resolve_map_num_proc", lambda requested: requested)
    table = pa.table({"body": [f"{i} cafe\u0301aba" for i in range(rows)]})
    config = replace(_config(num_proc=width), model_name_or_path=str(local_qwen_files))
    expected_ids = [row["input_ids"] for row in _stock_rows(Dataset(table), qwen_tokenizer, config)]
    expected = []
    batch_rows = streaming_parquet.PACK_BATCH_ROWS
    for first in range(0, rows, batch_rows):
        ids = pa.array(expected_ids[first : first + batch_rows], type=pa.list_(pa.int32()))
        expected.extend(pack_arrow_batch(pa.table({"input_ids": ids}), config.max_length, "bfd").to_pylist())
    source, output = tmp_path / "source.parquet", tmp_path / "prepared"
    pq.write_table(table, source, row_group_size=317)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(source), output=str(output))
    pool = streaming_parquet.ProcessPoolExecutor
    seen = []

    def observe_executor(*args, **kwargs):
        seen.append((kwargs["max_workers"], len(kwargs["initargs"][0])))
        return pool(*args, **kwargs)

    monkeypatch.setattr(streaming_parquet, "ProcessPoolExecutor", observe_executor)
    prepare_dataset_tool.run_dataset_preparation(args, config)
    saved = load_from_disk(output)["train"]
    assert seen == [(workers, slots)]
    assert len(saved.cache_files) == width
    assert saved.to_list() == expected

    if width == 16:
        metadata = load_preprocessed_metadata(str(output))
        stage = streaming_parquet._stage_raw_batch

        def fail_stage(raw, projected):
            if raw.name == "input-8.arrow":
                raw.write_bytes(b"partial")
                raise OSError("Injected capped staging failure")
            stage(raw, projected)

        monkeypatch.setattr(streaming_parquet, "_stage_raw_batch", fail_stage)
        with pytest.raises(OSError, match="Injected capped staging failure"):
            prepare_dataset_tool.run_dataset_preparation(replace(args, overwrite=True), config)
        assert seen == [(workers, slots)] * 2
        assert not output.with_name("prepared.halo-staging").exists()
        assert load_from_disk(output)["train"].to_list() == expected
        assert load_preprocessed_metadata(str(output)) == metadata


@pytest.mark.skipif(sys.platform != "linux" or datasets.__version__ != "5.0.1", reason="Linux Arrow publication")
@pytest.mark.parametrize("scenario", ["overlap", "short", "stage_failure", "worker_failure"])
def test_streaming_ipc_writer_overlaps_decode_and_keeps_publication_atomic(
    scenario,
    qwen_tokenizer,
    local_qwen_files,
    tmp_path,
    monkeypatch,
):
    _require_compiler()
    monkeypatch.delenv("HALO_DATASET_NUM_PROC", raising=False)
    monkeypatch.setattr(streaming_parquet, "available_cpu_count", lambda: 5)
    texts = [f"{i} ab" + "aba" * (i % 37) for i in range(1500 if scenario == "short" else 3211)]
    texts[999:1002] = ["e\u0301\0ab", "<think>aba", "a" * 70]
    table = pa.table({"body": texts, "id": [f"source-{i}" for i in range(len(texts))]})
    config = replace(_config(num_proc=2), model_name_or_path=str(local_qwen_files))
    expected = preprocess_dataset(Dataset(table), qwen_tokenizer, config)
    source, output = tmp_path / "source.parquet", tmp_path / "prepared"
    pq.write_table(table, source, row_group_size=317)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(source), output=str(output))
    failing = scenario in ("stage_failure", "worker_failure")
    if failing:
        prepare_dataset_tool.run_dataset_preparation(args, config)
        previous_metadata = load_preprocessed_metadata(str(output))

    writer_started, following_decoded = threading.Event(), threading.Event()
    first_worker = multiprocessing.get_context("fork").Event()
    consumed_failed_input = multiprocessing.get_context("fork").Event()
    raw_batches = streaming_parquet._raw_batches
    stage_raw = streaming_parquet._stage_raw_batch
    encode = streaming_parquet.encode_qwen3_ids_for_bfd

    def observe_decode(parquet):
        batches = iter(raw_batches(parquet))
        batch_rows = streaming_parquet.PACK_BATCH_ROWS
        for index in range((len(table) + batch_rows - 1) // batch_rows):
            if scenario == "overlap" and index == 2:
                assert writer_started.wait(10), "The writer did not start before the next decode"
            batch = next(batches)
            if index == 2:
                following_decoded.set()
            yield batch
        yield from batches

    def observe_write(raw, projected):
        if raw.name == "input-0.arrow":
            assert threading.current_thread() is threading.main_thread()
        if scenario == "overlap" and raw.name == "input-1.arrow":
            assert threading.current_thread() is not threading.main_thread()
            assert first_worker.wait(10), "No worker consumed the first staged input"
            writer_started.set()
            assert following_decoded.wait(10), "The next decode waited for the pending write"
        if scenario == "stage_failure" and raw.name == "input-2.arrow":
            raw.write_bytes(b"partial")
            raise OSError("Injected staging failure")
        stage_raw(raw, projected)

    def observe_worker(batch, width, *, plan):
        first = batch[0].as_py()
        if first == texts[0]:
            first_worker.set()
        if failing and first == texts[2000]:
            consumed_failed_input.set()
            if scenario == "worker_failure":
                raise RuntimeError("Injected worker failure")
        return encode(batch, width, plan=plan)

    def reject_writer(*args, **kwargs):
        raise AssertionError("A two-batch bake started an IPC writer")

    monkeypatch.setattr(streaming_parquet, "_raw_batches", observe_decode)
    monkeypatch.setattr(streaming_parquet, "_stage_raw_batch", observe_write)
    monkeypatch.setattr(streaming_parquet, "encode_qwen3_ids_for_bfd", observe_worker)
    if scenario == "short":
        monkeypatch.setattr(streaming_parquet, "ThreadPoolExecutor", reject_writer)
    if failing:
        error = OSError if scenario == "stage_failure" else RuntimeError
        with pytest.raises(error, match="Injected .* failure"):
            prepare_dataset_tool.run_dataset_preparation(replace(args, overwrite=True), config)
        assert consumed_failed_input.is_set() == (scenario == "worker_failure")
        assert load_preprocessed_metadata(str(output)) == previous_metadata
    else:
        prepare_dataset_tool.run_dataset_preparation(args, config)
    assert not output.with_name("prepared.halo-staging").exists()
    assert not any(thread.name.startswith("halo-parquet-ipc") for thread in threading.enumerate())
    saved = load_from_disk(output)["train"]
    assert saved.features == expected["train"].features
    assert saved[:] == expected["train"][:]
    metadata = load_preprocessed_metadata(str(output))
    assert metadata == replace(expected["metadata"], created_at=metadata.created_at)


@pytest.mark.skipif(sys.platform != "linux" or datasets.__version__ != "5.0.1", reason="Linux Arrow publication")
@pytest.mark.parametrize("failure", ["retry", "corrupt", "worker"])
def test_streaming_snappy_lanes_join_before_retry_or_failed_overwrite(
    failure, local_qwen_files, tmp_path, monkeypatch, caplog
):
    _require_compiler()
    monkeypatch.delenv("HALO_DATASET_NUM_PROC", raising=False)
    monkeypatch.setattr(streaming_parquet, "available_cpu_count", lambda: 14)
    config = replace(_config(num_proc=3), model_name_or_path=str(local_qwen_files))
    count = streaming_parquet.PACK_BATCH_ROWS * 4 + 19
    table = pa.table({"body": [f"{i} cafe\u0301\0" + "aba" * (i % 43) for i in range(count)], "id": range(count)})
    source, output = tmp_path / "source.parquet", tmp_path / "prepared"
    pq.write_table(table, source, use_dictionary=False, data_page_size=1024, write_batch_size=79)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(source), output=str(output))
    with caplog.at_level(logging.INFO):
        prepare_dataset_tool.run_dataset_preparation(args, config)
    assert "Decoded local Parquet text with two Snappy lanes" in caplog.text
    previous = load_from_disk(output)["train"].to_list()
    previous_metadata = load_preprocessed_metadata(str(output))

    with pa.memory_map(str(source)) as mapped, pq.ParquetFile(mapped) as parquet:
        _, pages, _ = parquet_snappy._index_text(mapped, parquet, table.schema, 0)
    late = pages[-1].offset
    if failure == "corrupt":
        source = Path(shutil.copyfile(source, tmp_path / "broken.parquet"))
        with source.open("r+b") as stream:
            stream.seek(late)
            stream.write(b"\0")
        with pq.ParquetFile(source) as parquet, pytest.raises((OSError, pa.ArrowException)):
            list(parquet.iter_batches(batch_size=streaming_parquet.PACK_BATCH_ROWS, use_threads=False))

    pools, restarts, parallel_calls = [], [], []
    executor, decompress, ordinary = (
        streaming_parquet.ProcessPoolExecutor,
        parquet_snappy._decompress,
        streaming_parquet._raw_batches,
    )

    def observe_executor(*args, **kwargs):
        pool = executor(*args, **kwargs)
        pools.append(pool)
        return pool

    def observe_decompress(*args):
        if threading.current_thread().name.startswith("halo-snappy"):
            if not parallel_calls:
                assert len(pools) == 1 and len(pools[0]._processes) == 3
            parallel_calls.append(args[-1].offset)
            if failure == "retry" and args[-1].offset == late:
                raise parquet_snappy.UnsupportedSnappyPages("Injected late decoder refusal")
        return decompress(*args)

    def observe_restart(reader):
        assert all(not thread.name.startswith("halo-snappy") for thread in threading.enumerate())
        restarts.append(True)
        return ordinary(reader)

    encode = streaming_parquet.encode_qwen3_ids_for_bfd

    def fail_worker(text, width, *, plan):
        if text[0].as_py().startswith(f"{streaming_parquet.PACK_BATCH_ROWS * 2} "):
            raise RuntimeError("Injected worker failure")
        return encode(text, width, plan=plan)

    monkeypatch.setattr(streaming_parquet, "ProcessPoolExecutor", observe_executor)
    monkeypatch.setattr(parquet_snappy, "_decompress", observe_decompress)
    monkeypatch.setattr(streaming_parquet, "_raw_batches", observe_restart)
    retry_args = replace(args, input=str(source), overwrite=True)
    if failure == "retry":
        prepare_dataset_tool.run_dataset_preparation(retry_args, config)
        assert restarts == [True]
    elif failure == "corrupt":
        with pytest.raises(DatasetGenerationError):
            prepare_dataset_tool.run_dataset_preparation(retry_args, config)
        assert restarts == [True]
    else:
        monkeypatch.setattr(streaming_parquet, "_PENDING_INPUT_BYTES", 1)
        monkeypatch.setattr(streaming_parquet, "encode_qwen3_ids_for_bfd", fail_worker)
        with pytest.raises(RuntimeError, match="Injected worker failure"):
            prepare_dataset_tool.run_dataset_preparation(retry_args, config)
        assert not restarts
    assert parallel_calls
    assert load_from_disk(output)["train"].to_list() == previous
    metadata = load_preprocessed_metadata(str(output))
    assert metadata == (
        replace(previous_metadata, created_at=metadata.created_at) if failure == "retry" else previous_metadata
    )
    assert not output.with_name("prepared.halo-staging").exists()
    assert all(not thread.name.startswith(("halo-snappy", "halo-parquet-ipc")) for thread in threading.enumerate())


@pytest.mark.parametrize(
    "qwen_tokenizer", [[('"', "\\"), ("\u0120", "\u00c3"), ("\u0120\u00c3", "\u00a9")]], indirect=True
)
@pytest.mark.skipif(sys.platform != "linux" or datasets.__version__ != "5.0.1", reason="Linux Arrow publication")
def test_streaming_parquet_releases_capacity_from_finished_shards(
    qwen_tokenizer, local_qwen_files, tmp_path, monkeypatch
):
    _require_compiler()
    monkeypatch.delenv("HALO_DATASET_NUM_PROC", raising=False)
    monkeypatch.setattr(streaming_parquet, "available_cpu_count", lambda: 5)
    texts = ["first"] + ["ab" if i % 2 else "é <think>" for i in range(9999)]
    table = pa.table({"body": pa.array(texts, type=pa.large_string())})
    source = tmp_path / "source.parquet"
    pq.write_table(table, source)
    output = tmp_path / "prepared"
    config = replace(_config(num_proc=4), model_name_or_path=str(local_qwen_files))
    expected = preprocess_dataset(Dataset(table), qwen_tokenizer, config)["train"]
    first_may_finish = multiprocessing.get_context("fork").Event()
    raw_batches = streaming_parquet._raw_batches
    encode = streaming_parquet.encode_qwen3_ids_for_bfd

    def read_batches(parquet):
        for index, batch in enumerate(raw_batches(parquet)):
            if index == 9:
                first_may_finish.set()
            yield batch

    def encode_batch(batch, width, **kwargs):
        if batch[0].as_py() == "first" and not first_may_finish.wait(timeout=20):
            raise RuntimeError("Another shard could not release input capacity")
        return encode(batch, width, **kwargs)

    monkeypatch.setattr(streaming_parquet, "_raw_batches", read_batches)
    monkeypatch.setattr(streaming_parquet, "encode_qwen3_ids_for_bfd", encode_batch)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(source), output=str(output))
    prepare_dataset_tool.run_dataset_preparation(args, config)
    saved = load_from_disk(output)["train"]
    assert first_may_finish.is_set()
    assert saved.features == expected.features
    assert saved[:] == expected[:]


def test_native_qwen_builds_escaped_merges_without_decoding_the_model_in_python(
    qwen_tokenizer, local_qwen_files, monkeypatch, caplog
):
    _require_compiler()
    source = _source(['"\\', " \u00e9", "<think>ab", "\0\n"], "serialized-vocabulary")
    config = replace(_config(), model_name_or_path=str(local_qwen_files))
    expected = _stock_rows(source, qwen_tokenizer, config)
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")

    def read_additions(payload):
        additions = json.loads(payload)
        assert isinstance(additions, list)
        return additions

    monkeypatch.setattr(qwen3_native, "json", SimpleNamespace(loads=read_additions))
    assets = qwen3_native.load_local_qwen3_tokenizer(str(local_qwen_files), AutoTokenizer.from_pretrained)

    assert assets is not None and len(assets) == len(qwen_tokenizer)
    assert list(tokenize_dataset(source, assets, config)) == expected
    assert _NATIVE_LOG in caplog.text


def test_local_qwen_uses_stock_for_unsupported_source_and_rejects_modified_assets(qwen_tokenizer, local_qwen_files):
    _require_compiler()
    loads = []

    def load_stock(directory):
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        loads.append(tokenizer)
        return tokenizer

    assets = qwen3_native.load_local_qwen3_tokenizer(str(local_qwen_files), load_stock)
    assert assets is not None
    source = _source(["ab", "<think>e\u0301"], "local-qwen-fallback").add_column("input_ids", [[0], [1]])
    config = replace(_config(), model_name_or_path=str(local_qwen_files))
    assert list(tokenize_dataset(source, assets, config)) == _stock_rows(source, qwen_tokenizer, config)
    assert len(loads) == 1
    (local_qwen_files / "tokenizer_config.json").write_text('{"split_special_tokens":true}', encoding="utf-8")
    assert qwen3_native.load_local_qwen3_tokenizer(str(local_qwen_files), load_stock) is None
    assert len(loads) == 1


def test_local_native_build_starts_between_config_and_snapshot_reads(local_qwen_files, monkeypatch):
    _require_compiler()
    names = {"config.json", "tokenizer_config.json", "tokenizer.json"}
    events = []
    read = Path.read_bytes

    def observe(path):
        if path.parent == local_qwen_files and path.name in names:
            events.append(path.name)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", observe)
    with closing(qwen3_native.Qwen3EncoderBuild()) as build:
        monkeypatch.setattr(build, "start", lambda compiler: events.append("compile"))
        assert (
            qwen3_native.load_local_qwen3_tokenizer(
                str(local_qwen_files), AutoTokenizer.from_pretrained, encoder_build=build
            )
            is not None
        )
        assert events == ["config.json", "tokenizer_config.json", "compile", "tokenizer.json"]

        events.clear()
        config = local_qwen_files / "tokenizer_config.json"
        config.write_bytes(read(config) + b"\n")
        assert (
            qwen3_native.load_local_qwen3_tokenizer(
                str(local_qwen_files), AutoTokenizer.from_pretrained, encoder_build=build
            )
            is None
        )
        assert events == ["config.json", "tokenizer_config.json"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux compiler overlap")
@pytest.mark.parametrize("scratch_failure", [False, True])
def test_rejected_snapshot_cleans_failed_speculative_compile_before_stock_loader(
    local_qwen_files, qwen_tokenizer, monkeypatch, scratch_failure
):
    _require_compiler()
    snapshot = local_qwen_files / "tokenizer.json"
    snapshot.write_bytes(snapshot.read_bytes() + b"\n")
    config = replace(_config(), model_name_or_path=str(local_qwen_files))
    files = []
    scratch_requests = []

    def fail_scratch(**kwargs):
        scratch_requests.append(kwargs)
        raise OSError("compiler scratch is unavailable")

    def fail_build(command):
        files.append(Path(command[-1]).parent)
        raise OSError("compiler could not start")

    def stock_loader(config):
        if scratch_failure:
            assert len(scratch_requests) == 1 and not files
        else:
            assert len(files) == 1 and not files[0].exists()
        return qwen_tokenizer

    with closing(qwen3_native.Qwen3EncoderBuild()) as build:
        if scratch_failure:
            monkeypatch.setattr(qwen3_native, "tempfile", SimpleNamespace(TemporaryDirectory=fail_scratch))
        monkeypatch.setattr(build, "_launch", fail_build)
        monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", stock_loader)
        assert prepare_dataset_tool._load_text_bake_tokenizer(config, build) is qwen_tokenizer


def test_local_qwen_bake_uses_one_snapshot_when_tokenizer_config_is_replaced(
    local_qwen_files, tmp_path, monkeypatch, caplog
):
    _require_compiler()
    sources = DatasetDict(
        {
            "train": _source(["ab aba"], "snapshot-train"),
            "test": _source(["<think>e\u0301"], "snapshot-test").add_column("input_ids", [[0]]),
        }
    )
    data = tmp_path / "source"
    sources.save_to_disk(data)
    output = str(tmp_path / "prepared")
    config = replace(_config(), model_name_or_path=str(local_qwen_files))
    original = AutoTokenizer.from_pretrained(local_qwen_files, local_files_only=True)
    load_input = prepare_dataset_tool.load_input_dataset

    def replace_tokenizer_config(args):
        dataset = load_input(args)
        current = local_qwen_files / "tokenizer_config.json"
        updated = json.loads(current.read_text(encoding="utf-8"))
        updated["eos_token"] = "<replacement_eos>"
        replacement = tmp_path / "replacement.json"
        replacement.write_text(json.dumps(updated), encoding="utf-8")
        replacement.replace(current)
        return dataset

    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", replace_tokenizer_config)
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(data), output=output)
    prepare_dataset_tool.run_dataset_preparation(args, config)

    changed = AutoTokenizer.from_pretrained(local_qwen_files, local_files_only=True)
    assert changed.eos_token_id >= len(original)
    assert f"{_NATIVE_LOG} train split" in caplog.text
    assert f"{_NATIVE_LOG} test split" not in caplog.text
    metadata = load_preprocessed_metadata(output)
    assert metadata.tokenizer_vocab_size == len(original)
    saved = load_from_disk(output)
    for split in sources:
        [expected] = _stock_rows(sources[split], original, config)
        ids = expected["input_ids"]
        assert list(saved[split]) == [{"input_ids": ids, "seq_lengths": [len(ids)]}]


def test_native_map_preserves_selected_order_typed_empty_shard_and_cache(qwen_tokenizer, tmp_path, caplog):
    _require_compiler()
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")
    source = _source(["e\u0301", None, "", " \r\n", "\u017f'RE", None, "<think>\u0301", "ab" * 90], "qwen-map")
    source = source.select([1, 2, 5, 1, 7, 3, 0, 6])
    config = _config(num_proc=2)
    live = qwen_tokenizer.backend_tokenizer.to_str()
    expected = _stock_rows(source, qwen_tokenizer, config)
    tokenized = tokenize_dataset(source, qwen_tokenizer, config)

    assert _NATIVE_LOG in caplog.text
    assert tokenized.features == _TEXT_FEATURES and tokenized.format["type"] is None
    assert list(tokenized) == expected
    files = sorted((tmp_path / "cache").rglob("cache-*.arrow"))
    assert [len(Dataset.from_file(str(path))) for path in files] == [0, len(expected)]
    before = {path: path.stat().st_mtime_ns for path in files}
    cached = tokenize_dataset(source, qwen_tokenizer, config)
    assert list(cached) == expected and rank_stable_dataset_id(cached) == rank_stable_dataset_id(tokenized)
    assert before == {path: path.stat().st_mtime_ns for path in files}
    assert qwen_tokenizer.backend_tokenizer.to_str() == live


def test_native_unicode_guard_confirms_the_table_without_rescanning_every_class(monkeypatch):
    replace = qwen3_native.tokenizers.normalizers.Replace
    codepoints_checked = 0

    class CountingReplace:
        def __init__(self, *args):
            self.normalizer = replace(*args)

        def normalize_str(self, text):
            nonlocal codepoints_checked
            codepoints_checked += len(text)
            return self.normalizer.normalize_str(text)

    monkeypatch.setattr(qwen3_native.tokenizers.normalizers, "Replace", CountingReplace)
    classes = qwen3_native._unicode_classes()
    assert classes is not None
    assert hashlib.sha256(classes).hexdigest() == qwen3_native._UNICODE_CLASSES_SHA256
    scalars = 0x110000 - (0xE000 - 0xD800)
    assert scalars <= codepoints_checked < 2 * scalars


@pytest.mark.parametrize("qwen_tokenizer", [[("\u010a", "\u0120"), ("\u010a\u0120", "\u010a")]], indirect=True)
def test_native_unicode_guard_refuses_nul_class_drift(qwen_tokenizer, monkeypatch, caplog):
    _require_compiler()
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")
    # The fixture can merge newline, space and newline when they land in one piece.
    source = _source(["\0\n \n"], "nul-class-drift")
    config = _config()
    pinned = _stock_rows(source, qwen_tokenizer, config)
    assert list(tokenize_dataset(source, qwen_tokenizer, config, "pinned")) == pinned
    assert _NATIVE_LOG in caplog.text
    caplog.clear()

    def nul_is_a_letter(pattern):
        return pattern.replace(r"\p{L}", r"[\p{L}\x00]")

    state = json.loads(qwen_tokenizer.backend_tokenizer.to_str())
    for pretokenizer in state["pre_tokenizer"]["pretokenizers"]:
        if pretokenizer["type"] == "Split":
            pretokenizer["pattern"]["Regex"] = nul_is_a_letter(pretokenizer["pattern"]["Regex"])
    altered = tokenizers.Tokenizer.from_str(json.dumps(state))
    monkeypatch.setattr(qwen_tokenizer, "_tokenizer", altered)
    # Match the altered snapshot so only the live class guard can refuse native tokenization.
    monkeypatch.setattr(qwen3_native, "_LIVE_TOKENIZER_SHA256", hashlib.sha256(altered.to_str().encode()).hexdigest())
    stock = _stock_rows(source, qwen_tokenizer, config)
    assert stock != pinned
    original_regex = tokenizers.Regex
    monkeypatch.setattr(tokenizers, "Regex", lambda pattern: original_regex(nul_is_a_letter(pattern)))

    assert list(tokenize_dataset(source, qwen_tokenizer, config, "class-drift")) == stock
    assert _NATIVE_LOG not in caplog.text


def test_native_text_preserves_nfc_across_unicode_repertoires(qwen_tokenizer):
    _require_compiler()
    documents = [
        "Cafe\u0301 and \u212b\u0301",
        "\u1100\u1161\u11a8 and \u0344",
        "\u0958 and \u1b06",
        "\U00011347\U00011357 and e\u0301",
        "\U0002f868 and e\u0301",
        "<think>e\u0301",
        "ab" * 120 + "?" + "b" * 109 + " " + "ab" * 48,
    ]
    source = _source(documents, "native-normalization")
    tokenized = tokenize_dataset(source, qwen_tokenizer, _config())
    assert tokenized.features == _TEXT_FEATURES
    assert list(tokenized) == _stock_rows(source, qwen_tokenizer, _config())


@pytest.mark.parametrize(
    "qwen_tokenizer",
    [
        [("\u00c3", "\u00a9"), ("a", "\u00c3\u00a9"), ("\u0120a", "\u00c3\u00a9")]
        + [("cdefghijk"[:end], "cdefghijk"[end]) for end in range(1, 9)]
    ],
    indirect=True,
)
def test_native_words_preserve_boundaries_and_full_piece_bytes(qwen_tokenizer, caplog):
    _require_compiler()
    documents = ["a\u00e9", " a\u00e9", "a\u0301", "a\u00a0a", "a\0a", "'s ab\r\n", "  aba", "a1B", "A"]
    documents.extend(f"{word}! {word}x {word}" for word in ("cdefghijk"[:end] for end in range(1, 10)))
    documents += ["cdefg", "cdefx", "cdefghij", "cdefghix", "cdefghij\0", " ", ""]
    source = _source(documents, "native-word-boundaries")
    config = _config()
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")

    assert list(tokenize_dataset(source, qwen_tokenizer, config)) == _stock_rows(source, qwen_tokenizer, config)
    assert _NATIVE_LOG in caplog.text


@pytest.mark.parametrize(
    "qwen_tokenizer",
    [
        [
            ("c", "c"),
            ("cc", "c"),
            ("c", "f"),
            ("cf", "o"),
            ("d", "c"),
            ("dc", "e"),
            ("e", "d"),
            ("ed", "o"),
            ("\u0100", "a"),
        ]
        + [("fghijk"[:end], "fghijk"[end]) for end in range(1, 6)]
        + [("\u00c3", "\u00a9"), ("fghijk", "\u00c3\u00a9")]
    ],
    indirect=True,
)
def test_native_short_vocabulary_matches_stock_at_collisions_and_scan_edges(qwen_tokenizer):
    _require_compiler()
    words = ["ccc", "cfo", "chn", "dce", "dgc", "edo", "\0a", "fghijké", "fghijke\u0301"]
    words.extend("fghijklmno"[:length] for length in range(1, 11))
    edges = ["", " ", "!", "1", "'s", "'\u017f", "\r\n", "\u00a0", "\u0301", "é", "α", "\0", "<think>", "\U00011347"]
    texts = [f"{left}{word}{right}" for word, left, right in itertools.product(words, edges, edges)]
    source = _source(texts, "short-vocabulary-edges")
    column = source.data.column("body")
    stock_ids = [row["input_ids"] for row in _stock_rows(source, qwen_tokenizer, _config())]
    with qwen3_native.prepare_qwen3_text(qwen_tokenizer) as plan:
        assert plan is not None
        assert qwen3_native.encode_qwen3_ids(column, plan=plan).to_pylist() == stock_ids
        for width in (1, 2, 8, 4096):
            ids = qwen3_native.encode_qwen3_ids_for_bfd(column, width, plan=plan)
            assert ids.to_pylist() == [row[:width] for row in stock_ids]


def test_native_bake_preserves_packed_splits_and_saved_metadata(qwen_tokenizer, tmp_path, monkeypatch, caplog):
    _require_compiler()
    sources = DatasetDict(
        {
            "train": _source(["a", " ab", "a" * 31, None, "a" * 32, "ab a"], "qwen-train"),
            "validation": _source(["", "aba", "<think>ab", "\u00a0"], "qwen-validation"),
            "unused": _source(["abc"], "qwen-unused"),
        }
    )
    config = _config()
    with monkeypatch.context() as reference:
        reference.setattr(qwen3_native, "_LIVE_TOKENIZER_SHA256", "different")
        expected = preprocess_dataset(sources, qwen_tokenizer, config)

    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")
    destination = str(tmp_path / "prepared")
    preprocess_dataset(sources, qwen_tokenizer, config, output_dir=destination)
    saved = load_from_disk(destination)
    metadata = load_preprocessed_metadata(destination)

    assert caplog.text.count(_NATIVE_LOG) == 2
    assert set(saved) == {"train", "test"}
    for split in saved:
        assert saved[split].features == expected[split].features
        assert saved[split][:] == expected[split][:]
        assert all(
            sum(lengths) == len(ids)
            for ids, lengths in zip(
                saved[split]["input_ids"],
                saved[split]["seq_lengths"],
                strict=True,
            )
        )
    expected_metadata = replace(expected["metadata"], created_at=metadata.created_at)
    assert metadata == expected_metadata


def test_native_spawn_workers_preserve_unicode_merge_order_and_fallback(qwen_tokenizer, caplog):
    _require_compiler()
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")
    source = _source(
        ["ab" * 90, "é𐐀𐄇\u202fX\0Y", "<think>e\u0301", "abc'ſ\r\n", "b" * 65, "</think>ab"],
        "spawn-qwen",
    ).select([5, 2, 0, 3, 4, 1])
    config = _config(num_proc=2)
    expected = _stock_rows(source, qwen_tokenizer, config)
    start_method = get_start_method(allow_none=True)
    set_start_method("spawn", force=True)
    try:
        tokenized = tokenize_dataset(source, qwen_tokenizer, config)
    finally:
        set_start_method(start_method, force=True)

    assert _NATIVE_LOG in caplog.text
    assert tokenized.features == _TEXT_FEATURES
    assert list(tokenized) == expected


def test_native_spawn_workers_refuse_replaced_snapshot(qwen_tokenizer, monkeypatch):
    _require_compiler()
    source = _source(["abab", "ababab", "abab", "ababab"], "spawn-replaced-snapshot")
    coordinated_map = tokenization.coordinated_map
    scratch = []

    def replace_snapshot(*args, **kwargs):
        directory = kwargs["fn_kwargs"]["plan"].library.parent
        scratch.append(directory)
        _remove_scratch_merges(directory / "tokenizer.json")
        return coordinated_map(*args, **kwargs)

    monkeypatch.setattr(tokenization, "coordinated_map", replace_snapshot)
    start_method = get_start_method(allow_none=True)
    set_start_method("spawn", force=True)
    try:
        with pytest.raises(RuntimeError, match="worker's tokenizer snapshot differs from the verified bytes"):
            tokenize_dataset(source, qwen_tokenizer, _config(num_proc=2))
    finally:
        set_start_method(start_method, force=True)

    assert len(scratch) == 1 and not scratch[0].exists()


def test_native_spawn_fallback_refuses_snapshot_replaced_after_initialization(qwen_tokenizer, monkeypatch):
    _require_compiler()
    monkeypatch.setattr(qwen3_native, "get_start_method", lambda: "spawn")
    with qwen3_native.prepare_qwen3_text(qwen_tokenizer, num_proc=2) as plan:
        assert plan is not None
        batch = pa.table({"body": ["abab"]})
        expected = _stock_rows(_source(["abab"], "spawn-fallback-control"), qwen_tokenizer, _config())
        assert qwen3_native.encode_qwen3_batch(batch, plan=plan, text_field="body").to_pylist() == expected
        _remove_scratch_merges(plan.library.parent / "tokenizer.json")

        fallback_batch = pa.table({"body": ["<think>abab"]})
        with pytest.raises(RuntimeError, match="worker's tokenizer snapshot differs from the verified bytes"):
            qwen3_native.encode_qwen3_batch(fallback_batch, plan=plan, text_field="body")


@pytest.mark.parametrize("artifact", ["class table", "encoder library"])
def test_native_spawn_refuses_replaced_encoder_artifacts(qwen_tokenizer, monkeypatch, artifact):
    _require_compiler()
    monkeypatch.setattr(qwen3_native, "get_start_method", lambda: "spawn")
    with qwen3_native.prepare_qwen3_text(qwen_tokenizer, num_proc=2) as plan:
        assert plan is not None
        if artifact == "class table":
            path = plan.library.parent / "classes.bin"
            classes = bytearray(path.read_bytes())
            assert classes[ord("a")] == 1
            classes[ord("a")] = 2
            path.write_bytes(classes)
        else:
            plan.library.write_bytes(plan.library.read_bytes() + b"\0")

        batch = pa.table({"body": ["abab"]})
        with pytest.raises(RuntimeError, match=rf"worker's {artifact} differs from the verified bytes"):
            qwen3_native.encode_qwen3_batch(batch, plan=plan, text_field="body")


def test_native_spawn_keeps_library_bytes_verified_through_loading(qwen_tokenizer, monkeypatch):
    _require_compiler()
    texts = ["abab"]
    expected = _stock_rows(_source(texts, "spawn-library-control"), qwen_tokenizer, _config())
    monkeypatch.setattr(qwen3_native, "get_start_method", lambda: "spawn")
    read_artifact = qwen3_native._read_verified_worker_artifact
    checks = []

    def replace_after_verification(path, *args):
        verified = read_artifact(path, *args)
        if path.suffix in {".so", ".dll"}:
            checks.append(path)
            if sys.platform == "win32":
                with pytest.raises(PermissionError):
                    path.write_bytes(b"corrupt image")
            else:
                path.write_bytes(b"corrupt image")
        return verified

    monkeypatch.setattr(qwen3_native, "_read_verified_worker_artifact", replace_after_verification)
    with qwen3_native.prepare_qwen3_text(qwen_tokenizer, num_proc=2) as plan:
        assert plan is not None
        encoded = qwen3_native.encode_qwen3_batch(pa.table({"body": texts}), plan=plan, text_field="body")
        assert encoded.to_pylist() == expected
        assert len(checks) == 1


def test_native_map_refuses_entirely_rejected_split(qwen_tokenizer, caplog):
    _require_compiler()
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")
    with pytest.raises(ValueError, match="Every example in the 'test' split was dropped during tokenization"):
        tokenize_dataset(_source([None, ""], "qwen-invalid"), qwen_tokenizer, _config(), "test")
    assert _NATIVE_LOG in caplog.text


def test_native_encode_failure_releases_library_before_removing_scratch(qwen_tokenizer, monkeypatch):
    _require_compiler()
    failure = pa.ArrowMemoryError("injected Arrow output allocation failure")
    batch = pa.table({"body": ["ab"]})

    def fail_arrow_allocation(*args, **kwargs):
        raise failure

    with pytest.raises(pa.ArrowMemoryError, match="injected Arrow output allocation failure") as error:
        with qwen3_native.prepare_qwen3_text(qwen_tokenizer) as plan:
            assert plan is not None
            monkeypatch.setattr(pa, "chunked_array", fail_arrow_allocation)
            qwen3_native.encode_qwen3_batch(batch, plan=plan, text_field="body")

    assert error.value is failure
    assert not plan.library.parent.exists()
    if sys.platform == "linux":
        # Linux allows unlinking a library while it is still mapped.
        assert str(plan.library) not in Path("/proc/self/maps").read_text()


def test_live_merge_change_uses_hf_with_original_row_contract(qwen_tokenizer, caplog):
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")
    source = _source(["ab", "\u00a0", "<think>"], "mutated-qwen")
    config = _config()
    before = _stock_rows(source, qwen_tokenizer, config)
    backend = qwen_tokenizer.backend_tokenizer
    backend.model = BPE(backend.get_vocab(with_added_tokens=False), [])
    after = _stock_rows(source, qwen_tokenizer, config)
    assert before != after
    assert list(tokenize_dataset(source, qwen_tokenizer, config)) == after
    assert _NATIVE_LOG not in caplog.text


def test_unpacked_custom_text_field_keeps_stock_truncation(qwen_tokenizer, caplog):
    caplog.set_level(logging.INFO, logger="halo.data.preprocessed.tokenization")
    source = _source(["ab" * 40, "", " "], "qwen-truncate")
    config = replace(_config(), pack_sequences=False, max_length=6)
    result = tokenize_dataset(source, qwen_tokenizer, config)
    assert list(result) == _stock_rows(source, qwen_tokenizer, config)
    assert len(result[0]["input_ids"]) == 6 and result[0]["input_ids"][-1] == qwen_tokenizer.eos_token_id
    assert _NATIVE_LOG not in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
