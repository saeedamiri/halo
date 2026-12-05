import json
import logging
import threading
from itertools import accumulate
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import DatasetDict, load_from_disk
from filelock import FileLock, Timeout
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

from halo.checkpoint.atomic import PUBLISH_STAGING_SUFFIX
from halo.data.collators.packing import DataCollatorWithPacking
from halo.data.preprocessed import native_bfd, streaming_parquet
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.native_bfd import native_bfd_library, pack_native_bfd
from halo.data.preprocessed.prepare_dataset_tool import (
    PrepareDatasetArguments,
    bake_scratch_path,
    run_dataset_preparation,
)
from halo.data.sources.loading import load_preprocessed_dataset

_MISSING = object()


@pytest.fixture
def local_tokenizer(tmp_path, monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    backend = Tokenizer(
        models.WordLevel({"[UNK]": 0, "</s>": 1, "<pad>": 2, "a": 3, "b": 4, "c": 5}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="</s>", pad_token="<pad>")
    path = tmp_path / "model"
    tokenizer.save_pretrained(path)
    GPT2Config().save_pretrained(path)
    return tokenizer, path


@pytest.mark.parametrize(("reject", "has_compiler"), [(False, True), (False, False), (True, True)])
def test_streamed_bake_reopens_exact_stock_rows_and_metadata(
    local_tokenizer, tmp_path, monkeypatch, caplog, reject, has_compiler
):
    tokenizer, model = local_tokenizer
    source = tmp_path / "source.parquet"
    texts = ["a b", "b c a", "c a", "b", "c b a c", "c "] * 167 + ["a " * 4097, "b </s>"]
    if reject:
        texts[1000] = None
    pq.write_table(pa.table({"id": list(map(str, range(len(texts)))), "text": texts}), source, row_group_size=337)
    config = PreprocessingConfig(
        model_name_or_path=str(model), mode="text", pack_sequences=True, max_length=4096, num_proc=2
    )
    stock, streamed = tmp_path / "stock", tmp_path / "streamed"
    with monkeypatch.context() as control:
        control.setattr(streaming_parquet, "supports_packed_arrow_publication", lambda: False)
        run_dataset_preparation(PrepareDatasetArguments(input=str(source), output=str(stock)), config)
    if not has_compiler:
        monkeypatch.setattr(native_bfd.shutil, "which", lambda _: None)
    with caplog.at_level(logging.INFO):
        run_dataset_preparation(PrepareDatasetArguments(input=str(source), output=str(streamed)), config)
    assert "Streaming local Parquet" in caplog.text
    if not has_compiler:
        assert "no supported C compiler is available" in caplog.text
    assert ("rejected raw documents" in caplog.text) == reject
    assert (streamed / "train" / "packed.arrow").is_file() == (not reject)
    expected = load_from_disk(stock)["train"]
    actual = load_from_disk(streamed)["train"]
    assert actual.features == expected.features
    assert actual.data.table.equals(expected.data.table)
    assert load_preprocessed_dataset(str(streamed))["train"].data.table.equals(expected.data.table)
    stamp = [json.loads((root / "metadata.json").read_text()) for root in (stock, streamed)]
    for metadata in stamp:
        metadata.pop("created_at", None)
    assert stamp[0] == stamp[1]
    assert any(
        row["input_ids"][end - 2 : end] == [tokenizer.eos_token_id] * 2
        for row in actual
        for end in accumulate(row["seq_lengths"])
    )
    long = next(row for row in actual if row["seq_lengths"] == [4096])
    assert long["input_ids"][-1] == tokenizer.convert_tokens_to_ids("a")
    multiple = next(row for row in actual if len(row["seq_lengths"]) > 1)
    batch = DataCollatorWithPacking(tokenizer=tokenizer).torch_call([multiple])
    boundary = multiple["seq_lengths"][0]
    assert batch["position_ids"][0, boundary - 1 : boundary + 1].tolist() == [boundary - 1, 0]
    assert batch["labels"][0, boundary].item() == -100


@pytest.mark.parametrize(
    "fault",
    [
        "missing-direct",
        "null-direct",
        "late-escape",
        "interrupted",
        "missing-replay",
        "filesystem-error",
        "reader-type",
    ],
)
def test_streamed_bake_recovers_only_from_direct_artifact_rejection(local_tokenizer, tmp_path, monkeypatch, fault):
    _, model = local_tokenizer
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    source = tmp_path / "source.parquet"
    destination = tmp_path / "prepared"
    staged = destination.with_name(destination.name + PUBLISH_STAGING_SUFFIX)
    scratch = Path(bake_scratch_path(str(destination)))
    pq.write_table(pa.table({"text": ["a b", "c d"]}), source)
    config = PreprocessingConfig(
        model_name_or_path=str(model), mode="text", pack_sequences=True, max_length=4096, num_proc=2
    )
    args = PrepareDatasetArguments(input=str(source), output=str(destination), overwrite=True)
    run_dataset_preparation(args, config)
    saved = load_from_disk(destination)["train"].data.table
    pq.write_table(pa.table({"text": ["b b", "b a"]}), source)
    read = DatasetDict.load_from_disk
    attempts = []
    direct_marker = staged / "direct-only"
    recovers = fault in ("missing-direct", "null-direct", "late-escape")

    def reopen(path, *args, **kwargs):
        if Path(path) == staged:
            with pytest.raises(Timeout):
                FileLock(f"{scratch}.lock").acquire(timeout=0)
            assert load_from_disk(destination)["train"].data.table.equals(saved)

            packed = staged / "train" / "packed.arrow"
            if packed.exists():
                attempts.append("direct")
                if fault == "interrupted":
                    raise KeyboardInterrupt("staged readback")
                if fault == "filesystem-error":
                    raise OSError("staged readback")
                if fault == "reader-type":
                    raise TypeError("reader failed with intact controls")
                direct_marker.touch()
                if fault in ("null-direct", "late-escape"):
                    state_path = packed.parent / "state.json"
                    state = json.loads(state_path.read_text(encoding="utf-8"))
                    state["_data_files"] = None if fault == "null-direct" else [{"filename": "../train/packed.arrow"}]
                    state_path.write_text(json.dumps(state), encoding="utf-8")
                else:
                    packed.unlink()
            else:
                attempts.append("ordinary")
                assert not direct_marker.exists()
                if fault == "missing-replay":
                    next((staged / "train").glob("*.arrow")).unlink()
        return read(path, *args, **kwargs)

    monkeypatch.setattr(DatasetDict, "load_from_disk", reopen)
    if recovers:
        run_dataset_preparation(args, config)
        assert load_preprocessed_dataset(str(destination))["train"].to_list() == [
            {"input_ids": [4, 4, 1, 4, 3, 1], "seq_lengths": [3, 3]}
        ]
        assert not (destination / "train" / "packed.arrow").exists()
    else:
        failure, message = {
            "interrupted": (KeyboardInterrupt, "staged readback"),
            "missing-replay": (FileNotFoundError, r"\.arrow"),
            "filesystem-error": (OSError, "staged readback"),
            "reader-type": (TypeError, "reader failed with intact controls"),
        }[fault]
        with pytest.raises(failure, match=message):
            run_dataset_preparation(args, config)
        assert load_from_disk(destination)["train"].data.table.equals(saved)

    expected_attempts = ["direct", "ordinary"] if recovers or fault == "missing-replay" else ["direct"]
    assert attempts == expected_attempts
    assert not staged.exists()
    assert not scratch.exists()
    assert not any(thread.name.startswith("halo-parquet-pack") for thread in threading.enumerate())


@pytest.mark.parametrize(
    ("control", "key", "value"),
    [
        ("dataset_dict.json", None, None),
        ("dataset_dict.json", "splits", _MISSING),
        ("dataset_dict.json", "splits", "train"),
        ("dataset_dict.json", "splits", ["train", "../test"]),
        ("train/state.json", None, "{"),
        ("train/state.json", "_split", "validation"),
        ("train/state.json", "_format_kwargs", None),
        ("train/state.json", "_format_type", "numpy"),
        ("train/state.json", "_format_columns", ["input_ids"]),
        ("train/state.json", "_output_all_columns", 0),
        ("train/state.json", "_fingerprint", _MISSING),
        ("train/state.json", "_data_files", _MISSING),
        ("train/state.json", "_data_files", None),
        ("train/state.json", "_data_files", {"filename": "data.arrow"}),
        ("train/state.json", "_data_files", []),
        ("train/state.json", "_data_files", [None]),
        ("train/state.json", "_data_files", [{}]),
        ("train/state.json", "_data_files", [{"filename": 4}]),
        ("train/state.json", "_data_files", [{"filename": "../../outside.arrow"}]),
        ("train/dataset_info.json", "features", []),
        ("train/dataset_info.json", "features", _MISSING),
        ("train/dataset_info.json", "version", []),
    ],
)
def test_streamed_bake_rejects_bad_controls_before_opening_the_direct_artifact(
    local_tokenizer, tmp_path, monkeypatch, control, key, value
):
    _, model = local_tokenizer
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    source = tmp_path / "source.parquet"
    destination = tmp_path / "prepared"
    staged = destination.with_name(destination.name + PUBLISH_STAGING_SUFFIX)
    outside = tmp_path / "outside.arrow"
    outside.write_bytes(b"untouched")
    pq.write_table(pa.table({"text": ["a b", "b a"]}), source)
    config = PreprocessingConfig(
        model_name_or_path=str(model), mode="text", pack_sequences=True, max_length=4096, num_proc=2
    )
    saved = DatasetDict.save_to_disk
    read = DatasetDict.load_from_disk
    direct_written = []
    reopened = []

    def damage_control(self, path, *args, **kwargs):
        saved(self, path, *args, **kwargs)
        if (staged / "train" / "packed.arrow").is_file() and Path(path) == staged:
            direct_written.append(path)
            target = staged / control
            if key is None:
                if value is None:
                    target.unlink()
                else:
                    target.write_text(value, encoding="utf-8")
            else:
                payload = json.loads(target.read_text(encoding="utf-8"))
                if value is _MISSING:
                    del payload[key]
                else:
                    payload[key] = value
                target.write_text(json.dumps(payload), encoding="utf-8")

    def reopen(path, *args, **kwargs):
        if Path(path) == staged:
            assert not (staged / "train" / "packed.arrow").exists()
            reopened.append(path)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(DatasetDict, "save_to_disk", damage_control)
    monkeypatch.setattr(DatasetDict, "load_from_disk", reopen)
    run_dataset_preparation(PrepareDatasetArguments(input=str(source), output=str(destination)), config)
    assert len(direct_written) == len(reopened) == 1
    assert load_from_disk(destination)["train"].to_list() == [{"input_ids": [3, 4, 1, 4, 3, 1], "seq_lengths": [3, 3]}]
    assert outside.read_bytes() == b"untouched"
    assert not staged.exists()


def test_native_bfd_matches_trl_on_sliced_fifo_groups(tmp_path):
    docs = [[90], [6] * 6, [7] * 6, [10] * 4, [11] * 4, [12] * 2, [13] * 2, [14] * 17, [91]]
    ids = pa.array(docs, type=pa.list_(pa.int32())).slice(1, len(docs) - 2)
    expected = _pack_bfd(pa.table({"input_ids": ids}), 10)
    with native_bfd_library(tmp_path) as library:
        if library is None:
            pytest.skip("native BFD compiler unavailable")
        actual = pack_native_bfd(ids, 10, library)
        assert actual.equals(expected)
        with pytest.raises(ValueError, match="null token IDs"):
            pack_native_bfd(pa.array([[3, None]], type=ids.type), 10, library)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
