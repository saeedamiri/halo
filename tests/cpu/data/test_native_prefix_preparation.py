import hashlib
import logging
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
from halo.data.preprocessed import native_prefix, packed_text, streaming_parquet
from halo.data.preprocessed.metadata import PreprocessingConfig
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
