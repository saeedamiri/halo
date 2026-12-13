"""Reassemble bounded flat Snappy Parquet text pages into contiguous Arrow batches."""

import sys
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import islice, pairwise
from struct import Struct

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

_MAX_HEADER_BYTES = 64 * 1024
_MAX_PAGES = 4096
_MAX_PAGE_BYTES = 16 * 1024**2
_MAX_PAGE_ROWS = 64 * 1024
_MAX_GROUP_PAGES = 64
_MAX_GROUP_OWNERS = 64 * 1024**2
_MAX_GROUP_BYTES = 32 * 1024**2
_MAX_AUXILIARY_BYTES = 64 * 1024**2
_MAX_FILE_BYTES = 4 * 1024**3
_MAX_COLUMNS = 32
_LANES = 2
_U32 = Struct("<I")
_VIEW = Struct("<I4sII")
_DATA_PAGE, _DICTIONARY_PAGE = 0, 2
_PLAIN, _RLE = 0, 3
_DICTIONARY_ENCODINGS = (2, 8)

# Compact Protocol types for the accepted Parquet PageHeader structures.
_STATS = (None, 8, 8, 6, 6, 8, 8, 1, 1)
_DATA_HEADER = (None, 5, 5, 5, 5, _STATS)
_DICTIONARY_HEADER = (None, 5, 5, 1)
_PAGE_HEADER = (None, 5, 5, 5, 5, _DATA_HEADER, None, _DICTIONARY_HEADER)


class UnsupportedSnappyPages(ValueError):
    """The ordinary Parquet reader handles the file."""


@dataclass(frozen=True, slots=True)
class _Page:
    offset: int
    compressed_bytes: int
    decoded_bytes: int
    rows: int
    encoding: int


def _require(condition, reason: str) -> None:
    if not condition:
        raise UnsupportedSnappyPages(reason)


def _unsigned(data: memoryview, start: int, limit: int) -> tuple[int, int]:
    value = 0
    for pos in range(start, min(start + limit, len(data))):
        byte = data[pos]
        value |= (byte & 127) << (7 * (pos - start))
        if byte < 128:
            return value, pos + 1
    raise UnsupportedSnappyPages("Truncated or oversized Parquet varint")


def _signed(data: memoryview, start: int, bits: int) -> tuple[int, int]:
    value, end = _unsigned(data, start, (bits + 6) // 7)
    _require(value < 1 << bits, "Parquet header integer overflow")
    return (value >> 1) ^ -(value & 1), end


def _compact_struct(data: memoryview, spec: tuple, pos: int = 0) -> tuple[dict, int]:
    fields = {}
    field = 0
    while pos < len(data):
        tag = data[pos]
        pos += 1
        if not tag:
            return fields, pos
        kind = tag & 15
        if tag >> 4:
            field += tag >> 4
        else:
            field, pos = _signed(data, pos, 16)
        expected = spec[field] if 0 < field < len(spec) else None
        _require(field not in fields and expected is not None, "Unexpected Parquet page header field")
        if isinstance(expected, tuple):
            _require(kind == 12, "Invalid nested Parquet page header")
            value, pos = _compact_struct(data, expected, pos)
        elif expected == 1:
            _require(kind in (1, 2), "Invalid Parquet header boolean")
            value = kind == 1
        elif expected == 8:
            _require(kind == expected, "Invalid Parquet header binary field")
            size, pos = _unsigned(data, pos, 5)
            pos += size
            _require(pos <= len(data), "Truncated Parquet header statistics")
            value = None
        else:
            _require(kind == expected, "Invalid Parquet header integer type")
            value, pos = _signed(data, pos, 32 if kind == 5 else 64)
        fields[field] = value
    raise UnsupportedSnappyPages("Truncated Parquet page header")


def _mapped_slice(mapped: pa.MemoryMappedFile, offset: int, size: int) -> pa.Buffer:
    with mapped.get_stream(offset, size) as stream:
        return stream.read_buffer(size)


def _scan_pages(mapped: pa.MemoryMappedFile, chunk, start: int, end: int) -> tuple[_Page | None, list[_Page]]:
    pages = []
    dictionary = None
    rows = decoded_bytes = 0
    cursor = start
    while cursor < end:
        _require(len(pages) < _MAX_PAGES, "Parquet page index exceeds its limit")
        data = _mapped_slice(mapped, cursor, min(end - cursor, _MAX_HEADER_BYTES))
        header, header_bytes = _compact_struct(memoryview(data).cast("B"), _PAGE_HEADER)
        kind, raw, compressed = (header.get(key, -1) for key in (1, 2, 3))
        payload = cursor + header_bytes
        _require(
            4 not in header and 0 < raw <= _MAX_PAGE_BYTES and 0 < compressed <= min(_MAX_PAGE_BYTES, end - payload),
            "Checksummed, invalid or oversized Parquet page",
        )
        if kind == _DICTIONARY_PAGE:
            _require(cursor == start and chunk.has_dictionary_page and 5 not in header, "Unexpected dictionary page")
            fields = header.get(7, {})
            encoding = fields.get(2)
            _require(encoding in (_PLAIN, _DICTIONARY_ENCODINGS[0]), "Unsupported Parquet dictionary encoding")
        else:
            _require(kind == _DATA_PAGE and 7 not in header, "Unsupported Parquet page type")
            _require(pages or cursor == chunk.data_page_offset, "Incorrect first data page offset")
            fields = header.get(5, {})
            encoding = fields.get(2)
            _require(
                (encoding == _PLAIN or (dictionary is not None and encoding in _DICTIONARY_ENCODINGS))
                and fields.get(3) == fields.get(4) == _RLE,
                "Unsupported Parquet data page encoding",
            )
        count = fields.get(1, 0)
        _require(0 < count <= _MAX_PAGE_ROWS, "Invalid Parquet page row count")
        page = _Page(payload, compressed, raw, count, encoding)
        if kind == _DICTIONARY_PAGE:
            dictionary = page
        else:
            rows += count
            _require(rows <= chunk.num_values, "Parquet pages exceed their column row count")
            pages.append(page)
        decoded_bytes += header_bytes + raw
        cursor = payload + compressed
    _require(
        rows == chunk.num_values
        and bool(dictionary) == chunk.has_dictionary_page
        and decoded_bytes == chunk.total_uncompressed_size,
        "Parquet footer disagrees with the text pages",
    )
    return dictionary, pages


def _index_text(mapped: pa.MemoryMappedFile, source: pq.ParquetFile, schema: pa.Schema, text_index: int):
    size = mapped.size()
    _require(
        sys.byteorder == "little"
        and 12 <= size <= _MAX_FILE_BYTES
        and source.num_row_groups == 1
        and len(source.schema) == len(schema) <= _MAX_COLUMNS,
        "Expected a bounded, flat Parquet row group",
    )
    footer = _mapped_slice(mapped, size - 8, 8)
    footer_start = size - 8 - _U32.unpack_from(footer)[0]
    _require(
        4 < footer_start < size - 8
        and footer.slice(4).to_pybytes() == _mapped_slice(mapped, 0, 4).to_pybytes() == b"PAR1",
        "Invalid Parquet file envelope",
    )
    group = source.metadata.row_group(0)
    _require(group.num_rows == source.metadata.num_rows > 0, "Invalid Parquet row group size")
    bounds = []
    auxiliary_bytes = 0
    for index, field in enumerate(schema):
        desc = source.schema.column(index)
        chunk = group.column(index)
        _require(
            desc.path == field.name
            and "." not in field.name
            and desc.max_repetition_level == 0
            and chunk.path_in_schema == field.name
            and not chunk.file_path
            and chunk.num_values == group.num_rows
            and not chunk.has_offset_index
            and not chunk.has_column_index,
            "Expected flat, local Parquet columns without page indexes",
        )
        begin = chunk.dictionary_page_offset if chunk.has_dictionary_page else chunk.data_page_offset
        end = begin + chunk.total_compressed_size
        _require(4 <= begin <= chunk.data_page_offset < end <= footer_start, "Invalid Parquet column bounds")
        bounds.append((begin, end))
        if index != text_index:
            _require(chunk.total_uncompressed_size > 0, "Invalid Parquet auxiliary column size")
            auxiliary_bytes += chunk.total_uncompressed_size
    ordered = sorted(bounds)
    _require(
        all(left[1] <= right[0] for left, right in pairwise(ordered)) and auxiliary_bytes <= _MAX_AUXILIARY_BYTES,
        "Overlapping or oversized Parquet columns",
    )
    desc = source.schema.column(text_index)
    text = group.column(text_index)
    _require(
        pa.types.is_string(schema.field(text_index).type)
        and desc.physical_type == "BYTE_ARRAY"
        and desc.logical_type.type == "STRING"
        and desc.max_definition_level in (0, 1)
        and text.compression == "SNAPPY",
        "Expected a flat Snappy UTF-8 text column",
    )
    dictionary, pages = _scan_pages(mapped, text, *bounds[text_index])
    return dictionary, pages, bool(desc.max_definition_level)


def _decompress(mapped: pa.MemoryMappedFile, codec: pa.Codec, page: _Page) -> pa.Buffer:
    compressed = _mapped_slice(mapped, page.offset, page.compressed_bytes)
    # Codec.decompress exposes the allocated capacity, so check the Snappy size before requesting it.
    actual, _ = _unsigned(memoryview(compressed).cast("B"), 0, 5)
    _require(actual == page.decoded_bytes, "Snappy size disagrees with its Parquet page header")
    raw = codec.decompress(compressed, page.decoded_bytes)
    _require(len(raw) == page.decoded_bytes, "Unexpected Snappy output buffer size")
    return raw


def _hybrid(data: memoryview, count: int, width: int) -> Iterator[int]:
    _require(width <= 32, "Invalid Parquet RLE bit width")
    mask = (1 << width) - 1
    remaining = count
    while remaining:
        header, pos = _unsigned(data, 0, 10)
        data = data[pos:]
        run = header >> 1
        _require(run and header < 1 << 64, "Invalid Parquet RLE run")
        if header & 1:
            _require(run <= (remaining + 7) // 8 and run * width <= len(data), "Invalid Parquet bit-packed run")
            for block in range(run):
                bits = int.from_bytes(data[block * width : (block + 1) * width], "little")
                used = min(remaining, 8)
                for shift in range(used):
                    yield (bits >> (shift * width)) & mask
                remaining -= used
            data = data[run * width :]
        else:
            size = (width + 7) // 8
            _require(run <= remaining and size <= len(data), "Invalid Parquet RLE run length")
            value = int.from_bytes(data[:size], "little")
            _require(value <= mask, "Invalid Parquet RLE value")
            for _ in range(run):
                yield value
            remaining -= run
            data = data[size:]
    _require(not len(data), "Trailing data in Parquet RLE stream")


def _string_views(owner: pa.Buffer, rows: int, nullable: bool, dictionary: pa.Array | None) -> pa.Array:
    data = memoryview(owner).cast("B")
    cursor = 0
    if nullable:
        _require(len(data) >= _U32.size, "Missing Parquet definition length")
        cursor = _U32.size + _U32.unpack_from(data)[0]
        _require(cursor <= len(data), "Truncated Parquet definition levels")
        _require(all(_hybrid(data[_U32.size : cursor], rows, 1)), "Null Parquet text")

    descriptors = bytearray(rows * _VIEW.size)
    if dictionary is not None:
        _require(cursor < len(data), "Missing Parquet dictionary index width")
        indexes = _hybrid(data[cursor + 1 :], rows, data[cursor])
        source = memoryview(dictionary.buffers()[1]).cast("B")
        for row, index in enumerate(indexes):
            _require(index < len(dictionary), "Parquet dictionary index out of bounds")
            descriptors[row * _VIEW.size : (row + 1) * _VIEW.size] = source[
                index * _VIEW.size : (index + 1) * _VIEW.size
            ]
        owner = dictionary.buffers()[2]
    else:
        for row in range(rows):
            _require(cursor + _U32.size <= len(data), "Missing Parquet byte-array length")
            size = _U32.unpack_from(data, cursor)[0]
            cursor += _U32.size
            end = cursor + size
            _require(end <= len(data), "Truncated Parquet byte array")
            start = row * _VIEW.size
            if size > 12:
                _VIEW.pack_into(descriptors, start, size, data[cursor : cursor + 4].tobytes(), 0, cursor)
            else:
                _U32.pack_into(descriptors, start, size)
                descriptors[start + _U32.size : start + _U32.size + size] = data[cursor:end]
            cursor = end
        _require(cursor == len(data), "Trailing bytes in Parquet byte-array page")
    values = pa.Array.from_buffers(pa.string_view(), rows, [None, pa.py_buffer(descriptors), owner], 0)
    values.validate(full=dictionary is None)
    return values


class _PageDecoder:
    def __init__(self, mapped: pa.MemoryMappedFile, pages: list[_Page]):
        self.mapped = mapped
        self.pages = iter(pages)
        self.codec = pa.Codec("snappy")
        self.pool = None

    def __iter__(self) -> Iterator[tuple[_Page, pa.Buffer]]:
        while self.pool is None:
            page = next(self.pages, None)
            if page is None:
                return
            yield page, _decompress(self.mapped, self.codec, page)

        pending = deque()
        for page in islice(self.pages, _LANES):
            pending.append((page, self.pool.submit(_decompress, self.mapped, self.codec, page)))
        while pending:
            page, future = pending.popleft()
            raw = future.result()
            following = next(self.pages, None)
            if following is not None:
                pending.append((following, self.pool.submit(_decompress, self.mapped, self.codec, following)))
            yield page, raw


def _contiguous_groups(
    decoder: _PageDecoder, dictionary_page: _Page | None, nullable: bool, batch_rows: int
) -> Iterator[pa.Array]:
    dictionary = None
    if dictionary_page is not None:
        raw = _decompress(decoder.mapped, decoder.codec, dictionary_page)
        dictionary = _string_views(raw, dictionary_page.rows, False, None)
        del raw
    pieces = []
    group_rows = logical_bytes = owner_bytes = 0
    # Keep one dictionary, the owners in the current group, and two prefetched data pages.
    for page, raw in decoder:
        uses_dictionary = page.encoding in _DICTIONARY_ENCODINGS
        array = _string_views(raw, page.rows, nullable, dictionary if uses_dictionary else None)
        del raw
        offset = 0
        while offset < page.rows:
            take = min(batch_rows - group_rows, page.rows - offset)
            piece = array.slice(offset, take)
            lengths = np.ndarray(take, "<u4", piece.buffers()[1], offset * _VIEW.size, (_VIEW.size,))
            logical_bytes += int(lengths.sum(dtype=np.uint64))
            owner_bytes += page.decoded_bytes
            _require(
                logical_bytes <= _MAX_GROUP_BYTES
                and owner_bytes <= _MAX_GROUP_OWNERS
                and len(pieces) < _MAX_GROUP_PAGES,
                "Parquet text group exceeds its admission limits",
            )
            pieces.append(piece)
            offset += take
            group_rows += take
            if group_rows == batch_rows:
                text = pc.cast(pa.concat_arrays(pieces) if len(pieces) > 1 else piece, pa.string())
                pieces.clear()
                group_rows = logical_bytes = owner_bytes = 0
                yield text
    if pieces:
        yield pc.cast(pa.concat_arrays(pieces) if len(pieces) > 1 else pieces[0], pa.string())


def snappy_batches(
    mapped: pa.MemoryMappedFile, source: pq.ParquetFile, text_index: int, batch_rows: int
) -> Iterator[pa.RecordBatch]:
    """Decode bounded data pages once, starting two lanes only after the first batch is consumed."""
    with ExitStack() as stack:
        try:
            schema = source.schema_arrow
            _require(0 < batch_rows <= _MAX_PAGE_ROWS, "Invalid Parquet batch row limit")
            dictionary, pages, nullable = _index_text(mapped, source, schema, text_index)
            decoder = _PageDecoder(mapped, pages)
            auxiliary_schema = schema.remove(text_index)
            names = auxiliary_schema.names
            auxiliary = source.iter_batches(batch_size=batch_rows, columns=names, use_threads=False) if names else None
            remaining = source.metadata.num_rows
            for index, text in enumerate(_contiguous_groups(decoder, dictionary, nullable, batch_rows)):
                _require(len(text) == min(remaining, batch_rows), "Parquet text group disagrees with the row count")
                remaining -= len(text)
                columns = []
                if auxiliary is not None:
                    batch = next(auxiliary, None)
                    _require(
                        batch is not None
                        and len(batch) == len(text)
                        and batch.schema.equals(auxiliary_schema)
                        and batch.nbytes <= _MAX_GROUP_BYTES,
                        "Parquet auxiliary group disagrees with the text group",
                    )
                    columns = batch.columns
                columns.insert(text_index, text)
                yield pa.RecordBatch.from_arrays(columns, schema=schema)
                if index == 0 and remaining:
                    # The caller submits the first pack batch, which starts every packing fork, before resuming.
                    decoder.pool = ThreadPoolExecutor(_LANES, thread_name_prefix="halo-snappy")
                    stack.callback(decoder.pool.shutdown, wait=True, cancel_futures=True)
            _require(not remaining and (auxiliary is None or next(auxiliary, None) is None), "Unexpected Parquet EOF")
        except (OSError, pa.ArrowException) as exc:
            raise UnsupportedSnappyPages("Cannot decode the bounded Parquet pages") from exc
