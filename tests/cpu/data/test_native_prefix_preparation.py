import hashlib
import logging
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers
from transformers import GPT2Config, PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

from halo.checkpoint.atomic import PUBLISH_STAGING_SUFFIX
from halo.data.collators.packing import DataCollatorWithPacking
from halo.data.pipeline.text_rows import encode_text_ids
from halo.data.preprocessed import native_prefix, packed_text, prepare_dataset_tool, streaming_parquet
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.packed_arrow import PackedArrowPublicationError
from halo.data.preprocessed.prepare_dataset_tool import (
    PrepareDatasetArguments,
    bake_scratch_path,
    run_dataset_preparation,
)
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import load_preprocessed_dataset

_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_ACTIVE_LOG = "Using native prefix encoding for packed Parquet"


@pytest.fixture
def pinned_model(tmp_path, monkeypatch):
    vocab = {symbol: index for index, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    pairs = [("a", "b"), ("b", "a"), ("ab", "a"), ("a", "a")]
    vocab.update({left + right: 256 + index for index, (left, right) in enumerate(pairs)})
    backend = Tokenizer(models.BPE(vocab, pairs, ignore_merges=True))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_SPLIT), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="</s>", pad_token="<pad>")
    model = tmp_path / "model"
    tokenizer.save_pretrained(model)
    GPT2Config().save_pretrained(model)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model)
    state = tokenizer.backend_tokenizer.to_str()
    # Keep the actual resolver, runtime checks, writer and C binding in the test path.
    monkeypatch.setattr(packed_text, "_PACKED_VOCAB_SIZE", len(tokenizer))
    monkeypatch.setattr(packed_text, "_PACKED_BACKEND_SHA256", hashlib.sha256(state.encode()).hexdigest())
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    assert packed_text.resolve_packed_backend_state(tokenizer) == state
    return tokenizer, state, model


@pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
def test_native_prefix_preserves_sliced_fallback_order_and_parallel_outputs(pinned_model, tmp_path, kind):
    tokenizer, state, _ = pinned_model
    literals = ["ab</s>ab", " x " * 4097 + "</s>"]
    values = ["aba " * 20, literals[0], "e\u0301 é А中B \x00 ١  👩‍🚀", "d" * 100, literals[1], "abaaba"]
    text = pa.array(["skip", *values, "skip"], type=kind).slice(1, len(values))
    stock = packed_text.build_packed_prefix_backend(state, 7)
    options = {
        "tokenizer": tokenizer,
        "max_length": 7,
        "append_eos": True,
        "truncate": False,
        "pack_width": 7,
        "packed_backend": stock,
    }
    expected = encode_text_ids(values, **options)
    with native_prefix.native_prefix_encoder(state, tmp_path) as encoder:
        if encoder is None:
            pytest.skip("The native prefix encoder requires its supported compiler and runtime")
        seen = []

        def exact(docs):
            seen.extend(docs)
            return encode_text_ids(docs, **options)

        actual = encoder.encode(text, 7, tokenizer.eos_token_id, exact)
        assert actual.equals(expected)
        assert seen == [literals[0], values[3], literals[1]]
        native_ids, _ = encoder._encode_arrow(text, 7, tokenizer.eos_token_id)
        assert native_ids.values.buffers()[1].size == 4 * sum(min(len(item.encode()) + 1, 7) for item in values)

        encode = partial(
            encoder.encode, width=7, eos=tokenizer.eos_token_id, fallback=partial(encode_text_ids, **options)
        )
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(encode, text.slice(0, 3))
            second = pool.submit(encode, text.slice(3))
            pieces = [first.result(), second.result()]

        raw = b"ab " * 4097 + b"\xf4\x90\x80\x80"
        offsets = np.array([0, len(raw)], dtype=np.int64 if pa.types.is_large_string(kind) else np.int32)
        malformed = pa.Array.from_buffers(kind, 1, [None, pa.py_buffer(offsets), pa.py_buffer(raw)])
        rejected, status = encoder._encode_arrow(malformed, 7, None)
        assert status.tolist() == [3]
        assert rejected.to_pylist() == [[]]
        with pytest.raises(UnicodeError):
            encode(malformed)
    assert pa.concat_arrays(pieces).equals(expected)
    assert not list(tmp_path.glob("prefix-lexer-*"))


@pytest.mark.parametrize("omit_native", [False, True])
def test_packed_bake_preserves_groups_causal_boundaries_and_interruptions(
    pinned_model, tmp_path, monkeypatch, caplog, omit_native
):
    tokenizer, state, model = pinned_model
    native_calls = []
    if omit_native:

        def missing_compiler(*_):
            raise OSError("compile unavailable")

        monkeypatch.setattr(native_prefix, "_bind", missing_compiler)
    else:
        with native_prefix.native_prefix_encoder(state, tmp_path) as available:
            if available is None:
                pytest.skip("The native prefix encoder requires its supported compiler and runtime")
        encode = native_prefix.NativePrefixEncoder.encode

        def observe(self, text, *args):
            native_calls.append((text.offset, len(text)))
            return encode(self, text, *args)

        monkeypatch.setattr(native_prefix.NativePrefixEncoder, "encode", observe)

    docs = ["ab", "ba </s>", "x " * 4097, "e\u0301 é 👩‍🚀", "abaaba", "ab\r\n/ \t", "x " * 40_000, " x" * 40_000]
    docs += ["ba"] * 992 + ["y " * 66_000]
    assert len(docs) == 1001
    source, output = tmp_path / "source.parquet", tmp_path / "prepared"
    config = PreprocessingConfig(
        model_name_or_path=str(model), mode="text", pack_sequences=True, max_length=4096, num_proc=2
    )
    args = PrepareDatasetArguments(input=str(source), output=str(output), overwrite=True)
    pq.write_table(pa.table({"text": pa.array(docs, type=pa.large_string())}), source, row_group_size=499)
    stock = tokenizer.backend_tokenizer.encode_batch_fast(docs, add_special_tokens=False)
    complete = [(item.ids + [tokenizer.eos_token_id])[: config.max_length] for item in stock]
    expected = pa.concat_tables(
        [
            _pack_bfd(pa.table({"input_ids": pa.array(group, type=pa.list_(pa.int32()))}), config.max_length)
            for group in (complete[:1000], complete[1000:])
        ]
    )
    with caplog.at_level(logging.INFO):
        run_dataset_preparation(args, config)
    assert (_ACTIVE_LOG in caplog.text) is not omit_native
    assert [length for _, length in native_calls] == ([] if omit_native else [7, 993, 1])
    if native_calls:
        assert native_calls[1][0] == native_calls[0][0] + native_calls[0][1]
    assert (output / "train/packed.arrow").is_file()
    published = load_preprocessed_dataset(str(output))["train"]
    assert published.data.table.equals(expected)
    sample = next(row for row in published if len(row["seq_lengths"]) > 1)
    batch = DataCollatorWithPacking(tokenizer=tokenizer).torch_call([sample])
    boundary = sample["seq_lengths"][0]
    assert batch["position_ids"][0, boundary].item() == 0
    assert batch["labels"][0, boundary].item() == -100
    assert tokenizer.backend_tokenizer.to_str() == state
    assert len(stock[2].ids) > config.max_length
    uncapped = tokenize_dataset(Dataset.from_dict({"text": [docs[2]]}), tokenizer, config)[0]
    assert uncapped["input_ids"] == [*stock[2].ids, tokenizer.eos_token_id]
    assert uncapped["attention_mask"] == [1] * len(uncapped["input_ids"])

    if not omit_native:

        def interrupt(*_, **__):
            raise KeyboardInterrupt("interrupt unpublished native bake")

        monkeypatch.setattr(streaming_parquet, "pack_native_bfd", interrupt)
        with pytest.raises(KeyboardInterrupt, match="interrupt unpublished"):
            run_dataset_preparation(args, config)
        assert load_preprocessed_dataset(str(output))["train"].data.table.equals(expected)
        assert not output.with_name(output.name + PUBLISH_STAGING_SUFFIX).exists()
        assert not Path(bake_scratch_path(str(output))).exists()

        def fail_pack(*_, **__):
            raise OSError("unpublished native pack failed")

        monkeypatch.setattr(streaming_parquet, "pack_native_bfd", fail_pack)
        run_dataset_preparation(args, config)
        assert not (output / "train/packed.arrow").exists()
        assert load_preprocessed_dataset(str(output))["train"].data.table.equals(expected)
    assert not output.with_name(output.name + PUBLISH_STAGING_SUFFIX).exists()
    assert not Path(bake_scratch_path(str(output))).exists()


def test_changed_backend_is_ineligible(pinned_model, tmp_path):
    tokenizer, state, _ = pinned_model
    tokenizer.backend_tokenizer.normalizer = normalizers.NFC()
    assert packed_text.resolve_packed_backend_state(tokenizer) is None
    assert tokenizer.backend_tokenizer.to_str() != state
    with native_prefix.native_prefix_encoder(tokenizer.backend_tokenizer.to_str(), tmp_path) as encoder:
        assert encoder is None


@pytest.fixture
def local_bundle(pinned_model, monkeypatch):
    tokenizer, _, model = pinned_model
    files = tuple(
        (name, hashlib.sha256((model / name).read_bytes()).hexdigest())
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json")
    )
    monkeypatch.setattr(packed_text, "_LOCAL_FILES", files)
    monkeypatch.setattr(packed_text, "_TOKENIZER_SHA256", files[-1][1])
    monkeypatch.setattr(packed_text, "_PACKED_EOS_TOKEN_ID", tokenizer.eos_token_id)
    assert packed_text.load_local_packed_tokenizer(str(model)) is not None
    return tokenizer, model


def test_local_snapshot_requires_unmodified_files_and_frontend(local_bundle, tmp_path, monkeypatch):
    _, model = local_bundle
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        path = model / name
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        assert packed_text.load_local_packed_tokenizer(str(model)) is None
        path.write_bytes(original)
    for name in ("added_tokens.json", "special_tokens_map.json", "chat_template.jinja", "additional_chat_templates"):
        path = model / name
        path.touch()
        assert packed_text.load_local_packed_tokenizer(str(model)) is None
        path.unlink()
    source = tmp_path / "source.parquet"
    pq.write_table(pa.table({"text": ["a"]}), source)
    config = PreprocessingConfig(
        model_name_or_path=str(model), mode="text", pack_sequences=True, num_proc=2, max_length=32
    )
    assert streaming_parquet.load_stream_tokenizer(str(source), config) is not None
    for option in ("eos_token", "pad_token", "bos_token", "chat_template", "trust_remote_code"):
        with monkeypatch.context() as patch:
            patch.setattr(config, option, True if option == "trust_remote_code" else "override")
            assert streaming_parquet.load_stream_tokenizer(str(source), config) is None
    monkeypatch.setattr(packed_text.tokenizers, "__version__", "unknown")
    assert packed_text.load_local_packed_tokenizer(str(model)) is None


def test_local_snapshot_accepts_raw_text_template_only_with_the_verified_backend(local_bundle, tmp_path, monkeypatch):
    tokenizer, model = local_bundle
    template = model / "chat_template.jinja"
    template.write_bytes(b"{{ messages | length }}\r\n")
    (model / "tekken.json").write_bytes(b"{}")
    monkeypatch.setattr(packed_text.transformers.utils, "is_mistral_common_available", lambda: False)
    snapshot = packed_text.load_local_packed_tokenizer(str(model))
    assert snapshot is not None
    replay = tmp_path / "replay"
    replay.mkdir()
    snapshot.save_snapshot(replay)
    assert (replay / template.name).read_bytes() == template.read_bytes()
    stock = PreTrainedTokenizerFast.from_pretrained(replay)
    assert stock.chat_template == template.read_text(encoding="utf-8")
    assert stock.backend_tokenizer.to_str() == tokenizer.backend_tokenizer.to_str()
    with monkeypatch.context() as patch:
        patch.setattr(packed_text.transformers.utils, "is_mistral_common_available", lambda: True)
        assert packed_text.load_local_packed_tokenizer(str(model)) is None
    template.write_bytes(b"\xff")
    assert packed_text.load_local_packed_tokenizer(str(model)) is None
    template.unlink()
    template.mkdir()
    assert packed_text.load_local_packed_tokenizer(str(model)) is None


def test_local_snapshot_loads_one_backend_and_replays_its_original_files(local_bundle, tmp_path, monkeypatch):
    tokenizer, model = local_bundle
    (model / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    source, output = tmp_path / "source.parquet", tmp_path / "output"
    config = PreprocessingConfig(
        model_name_or_path=str(model), mode="text", pack_sequences=True, num_proc=2, max_length=32
    )
    args = PrepareDatasetArguments(input=str(source), output=str(output), overwrite=True)
    docs = ["aba" * 100, "b</s>a", "a", "a\u0301\u01c5\u4e2d\r\n/"]
    pq.write_table(pa.table({"text": docs}), source)
    expected = _pack_bfd(
        pa.table(
            {"input_ids": encode_text_ids(docs, tokenizer=tokenizer, max_length=32, append_eos=True, truncate=False)}
        ),
        config.max_length,
    )
    snapshot = (model / "tokenizer.json").read_bytes()
    builds, loads = [], []
    stock = prepare_dataset_tool.load_tokenizer

    def build(serialized, width):
        builds.append((serialized, width))
        return packed_text.build_packed_prefix_backend(serialized, width)

    def load(options):
        loads.append(options.model_name_or_path)
        restored = stock(options)
        assert restored.chat_template == "{{ messages }}"
        return restored

    monkeypatch.setattr(streaming_parquet, "build_packed_prefix_backend", build)
    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", load)
    run_dataset_preparation(args, config)
    assert builds == [(snapshot, 32)]
    assert loads == []
    assert load_preprocessed_dataset(str(output))["train"].data.table.equals(expected)

    def reject_publication(*_, **__):
        (model / "tokenizer.json").write_bytes(b"{}")
        (model / "chat_template.jinja").write_bytes(b"\xff")
        raise PackedArrowPublicationError("Reject the unpublished stream")

    monkeypatch.setattr(prepare_dataset_tool, "finish_preprocessed_dataset", reject_publication)
    run_dataset_preparation(args, config)
    assert builds == [(snapshot, 32)] * 2
    assert len(loads) == 1 and loads[0] != str(model)
    assert not (output / "train/packed.arrow").exists()
    assert load_preprocessed_dataset(str(output))["train"].data.table.equals(expected)


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("cc"), reason="Requires the Linux compiler")
def test_native_plan_keeps_late_merge_ranks_and_checks_long_tails(tmp_path, monkeypatch):
    vocab = {symbol: index for index, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    pairs = [("a" * cut, "a" * (size - cut)) for size in range(2, 31) for cut in range(1, size)]
    pairs.append(("c", "d"))
    for left, right in pairs:
        vocab.setdefault(left + right, len(vocab))
    assert len(pairs) > len(vocab)
    backend = Tokenizer(models.BPE(vocab, pairs, ignore_merges=True))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_SPLIT), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.add_special_tokens(["</s>"])
    snapshot = backend.to_str(pretty=True).encode()
    monkeypatch.setattr(packed_text, "_TOKENIZER_SHA256", hashlib.sha256(snapshot).hexdigest())
    with native_prefix.native_prefix_encoder(snapshot, tmp_path) as encoder:
        assert encoder is not None
        text = "cde " * 33_000
        ids, status = encoder._encode_arrow(pa.array([text, text + "</s>"]), 2, None)
        assert status.tolist() == [0, 1]
        assert ids.to_pylist() == [[vocab["cd"], vocab["e"]], []]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
