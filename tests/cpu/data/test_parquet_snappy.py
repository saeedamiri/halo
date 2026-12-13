#!/usr/bin/env python
"""Compare bounded page decoding and batch boundaries against the stock reader."""

import threading
from contextlib import closing

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.preprocessed import parquet_snappy


@pytest.mark.parametrize("layout", ["plain", "dictionary", "mixed", "text_only", "required"])
def test_snappy_batches_decode_each_page_once_in_order(tmp_path, monkeypatch, layout):
    rows = 509
    names = [f"café\0{index}-" + "e\u0301" * (index % 37) for index in range(rows)]
    if layout == "dictionary":
        names = [names[i % 12] for i in range(rows)]
    fields = [pa.field("body", pa.string(), nullable=layout != "required", metadata={b"role": b"text"})]
    columns = [names]
    if layout != "text_only":
        fields = [pa.field("id", pa.int32()), *fields, pa.field("key", pa.string())]
        columns = [[x if x % 9 else None for x in range(rows)], names, ["α" if x % 2 else "β" for x in range(rows)]]
    table = pa.Table.from_arrays(columns, schema=pa.schema(fields, metadata={b"origin": b"fixture"}))
    path = tmp_path / "source.parquet"
    pq.write_table(
        table,
        path,
        compression="snappy",
        use_dictionary=layout in ("dictionary", "mixed"),
        dictionary_pagesize_limit=512 if layout == "mixed" else 65536,
        data_page_size=256,
        write_batch_size=11,
    )
    decompress = parquet_snappy._decompress
    calls = []

    def observe(*args):
        calls.append((args[-1].offset, threading.current_thread().name))
        return decompress(*args)

    monkeypatch.setattr(parquet_snappy, "_decompress", observe)
    with pa.memory_map(str(path)) as mapped, pq.ParquetFile(mapped) as source:
        text_index = table.schema.get_field_index("body")
        dictionary, pages, _ = parquet_snappy._index_text(mapped, source, table.schema, text_index)
        assert len(pages) > 2
        if layout == "mixed":
            assert dictionary and len({page.encoding for page in pages}) == 2
        with closing(parquet_snappy.snappy_batches(mapped, source, text_index, 37)) as candidate:
            first = next(candidate)
            assert calls and all(name == threading.main_thread().name for _, name in calls)
            actual = [first, *candidate]
        expected = list(source.iter_batches(batch_size=37, use_threads=False))
    for wanted, got in zip(expected, actual, strict=True):
        assert wanted.equals(got, check_metadata=True)
        assert isinstance(got.column(text_index), pa.StringArray)
    assert any(name.startswith("halo-snappy") for _, name in calls)
    assert sorted(offset for offset, _ in calls) == sorted(
        page.offset for page in ([dictionary] if dictionary else []) + pages
    )
    assert all(not thread.name.startswith("halo-snappy") for thread in threading.enumerate())


@pytest.mark.parametrize(
    "options",
    [
        {"compression": "gzip"},
        {"write_page_checksum": True},
        {"write_page_index": True},
        {"row_group_size": 93},
        {"data_page_version": "2.0"},
        {"use_dictionary": False, "column_encoding": "DELTA_LENGTH_BYTE_ARRAY"},
    ],
)
def test_snappy_batches_defer_unsupported_layouts_to_stock(tmp_path, options):
    table = pa.table({"body": ["日本語" * (i % 31 + 1) for i in range(500)]})
    path = tmp_path / "ordinary.parquet"
    pq.write_table(table, path, **({"compression": "snappy"} | options))
    with pa.memory_map(str(path)) as mapped, pq.ParquetFile(mapped, page_checksum_verification=True) as source:
        with pytest.raises(parquet_snappy.UnsupportedSnappyPages):
            list(parquet_snappy.snappy_batches(mapped, source, 0, 37))
        assert source.read().equals(table, check_metadata=True)


def test_snappy_batches_reject_dictionary_expansion_before_cast(tmp_path, monkeypatch):
    table = pa.table({"body": ["x" * 800] * 100})
    path = tmp_path / "large_group.parquet"
    pq.write_table(table, path, compression="snappy")

    def reject_cast(*args):
        pytest.fail("A group exceeding the logical byte budget reached materialization")

    monkeypatch.setattr(parquet_snappy, "_MAX_GROUP_BYTES", 4096)
    monkeypatch.setattr(parquet_snappy.pc, "cast", reject_cast)
    with pa.memory_map(str(path)) as mapped, pq.ParquetFile(mapped) as source:
        with pytest.raises(parquet_snappy.UnsupportedSnappyPages, match="admission limits"):
            list(parquet_snappy.snappy_batches(mapped, source, 0, 50))
        assert source.read().equals(table)


def test_snappy_batches_reject_late_malformed_size_like_stock(tmp_path):
    table = pa.table({"body": [f"{i}-" + "ñ" * (i % 53 + 1) for i in range(400)]})
    path = tmp_path / "malformed.parquet"
    pq.write_table(table, path, use_dictionary=False, data_page_size=256, write_batch_size=13)
    with pa.memory_map(str(path)) as mapped, pq.ParquetFile(mapped) as source:
        _, pages, _ = parquet_snappy._index_text(mapped, source, table.schema, 0)
    with path.open("r+b") as stream:
        stream.seek(pages[-1].offset)
        stream.write(b"\0")
    with pa.memory_map(str(path)) as mapped, pq.ParquetFile(mapped) as source:
        with pytest.raises((OSError, pa.ArrowException)):
            list(source.iter_batches(batch_size=19, use_threads=False))
        with closing(parquet_snappy.snappy_batches(mapped, source, 0, 19)) as candidate:
            assert next(candidate).column(0).to_pylist() == table.column(0)[:19].to_pylist()
            with pytest.raises(parquet_snappy.UnsupportedSnappyPages, match="Snappy size"):
                list(candidate)
    assert all(not thread.name.startswith("halo-snappy") for thread in threading.enumerate())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
