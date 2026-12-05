import logging

import datasets
import pyarrow as pa
import pytest
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import encode_text_batch
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset


@pytest.fixture
def tokenizer():
    tokens = ("[UNK]", "</s>", "a", "e", "é", "́", "世", "界", "世界", "١", "٢", "١٢")
    vocab = {token: index for index, token in enumerate(tokens)}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[("世", "界"), ("١", "٢")], unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="</s>", unk_token="[UNK]")


def _stock_rows(tokenizer, values, *, append_eos, truncate, width):
    rows = []
    for text in values:
        if not isinstance(text, str) or not text:
            continue
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        if truncate:
            ids = ids[: width - int(append_eos)]
        if append_eos:
            ids = [*ids, tokenizer.eos_token_id]
        if ids:
            rows.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
    return rows


@pytest.mark.parametrize(("pack", "append_eos"), [(True, True), (False, True), (False, False)])
@pytest.mark.parametrize("backend_parallelism", [None, "false"])
def test_tokenize_dataset_retains_stock_order_features_and_literal_specials(
    tokenizer, tmp_path, monkeypatch, caplog, pack, append_eos, backend_parallelism
):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    if backend_parallelism is None:
        monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
    else:
        monkeypatch.setenv("TOKENIZERS_PARALLELISM", backend_parallelism)
    values = [None, ""] * 130 + ["é", "é", "a</s>a", "a\x00\t\r\n 世界 ١٢", "a " * 4097, " ", "🌍"]
    source = datasets.Dataset.from_dict({"text": values, "labels": [2] * len(values)})
    config = PreprocessingConfig(
        model_name_or_path="local", mode="text", pack_sequences=pack, max_length=4, append_eos=append_eos, num_proc=2
    )
    expected = _stock_rows(tokenizer, values, append_eos=append_eos, truncate=not pack, width=4)
    with caplog.at_level(logging.INFO):
        actual = tokenize_dataset(source, tokenizer, config)
    assert "Encoding raw text in batches directly to Arrow" in caplog.text
    assert "using the row tokenizer" not in caplog.text
    assert list(actual) == expected
    assert actual.features.arrow_schema.remove_metadata() == pa.schema(
        [("input_ids", pa.list_(pa.int32())), ("attention_mask", pa.list_(pa.int8()))]
    )
    assert actual[0]["input_ids"] != actual[1]["input_ids"]
    if pack:
        assert len(actual[4]["input_ids"]) == 4097 + int(append_eos)


def test_tokenize_dataset_refuses_all_rejected_but_preserves_empty_input(tokenizer, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    config = PreprocessingConfig(model_name_or_path="local", mode="text", append_eos=False, num_proc=2)
    tokenizer.backend_tokenizer.normalizer = normalizers.Strip()
    source = datasets.Dataset.from_dict({"text": ["", None, "  "]})
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(source, tokenizer, config)
    empty = source.select([])
    result = tokenize_dataset(empty, tokenizer, config)
    assert len(result) == 0 and result.column_names == []


def test_direct_batch_filters_malformed_values_and_keeps_empty_arrow_types(tokenizer):
    values = [None, "", 42, "a</s>"]
    options = {"tokenizer": tokenizer, "max_length": 4096, "append_eos": True, "truncate": False}
    assert encode_text_batch(values, **options).to_pylist() == _stock_rows(
        tokenizer, values, append_eos=True, truncate=False, width=4096
    )
    table = encode_text_batch(values[:-1], **options)
    assert len(table) == 0
    assert table.schema.types == [pa.list_(pa.int32()), pa.list_(pa.int8())]


def test_tokenize_dataset_with_frontend_special_setting(tokenizer, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    tokenizer.split_special_tokens = True
    values = ["</s>a", "a</s>"]
    expected = _stock_rows(tokenizer, values, append_eos=True, truncate=False, width=4096)
    tokenizer.backend_tokenizer.encode_special_tokens = False
    source = datasets.Dataset.from_dict({"text": values})
    config = PreprocessingConfig(model_name_or_path="local", mode="text", pack_sequences=True, num_proc=2)
    assert list(tokenize_dataset(source, tokenizer, config)) == expected


def test_tokenize_dataset_keeps_file_backed_selections_distinct(tokenizer, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    values = ["a", "世界", "é", "é", "١٢"]
    path = tmp_path / "source"
    datasets.Dataset.from_dict({"text": values}).save_to_disk(path)
    source = datasets.load_from_disk(path)
    config = PreprocessingConfig(model_name_or_path="local", mode="text", pack_sequences=True, num_proc=2)
    for indices in ([0, 1], [1, 2], [4, 0]):
        dataset = source.select(indices)
        expected = _stock_rows(
            tokenizer, [values[i] for i in indices], append_eos=True, truncate=False, width=config.max_length
        )
        assert list(tokenize_dataset(dataset, tokenizer, config)) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
