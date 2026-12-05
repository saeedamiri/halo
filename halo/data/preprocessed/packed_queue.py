"""Memory admission and ordered publication for native text packing groups."""

from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc

_ENCODE_BATCH_BYTES = 128 * 1024
_ACTIVE_BYTES = 896 * 1024**2
_OUTPUT_BYTES = 96 * 1024**2


@dataclass(frozen=True)
class _GroupCharge:
    batches: tuple[tuple[int, int], ...]
    active_bytes: int
    output_bytes: int


class PackAdmissionError(ValueError):
    """The stock path must handle a group outside the bounded native path."""


def _arrow_bytes(arrays: Iterable[pa.Array]) -> int:
    owners = set()
    for array in arrays:
        for buffer in array.buffers():
            if buffer is not None:
                # Slicing a buffer can leave a much larger parent alive.
                while buffer.parent is not None:
                    buffer = buffer.parent
                owners.add((buffer.address, buffer.size))
    return sum(size for _, size in owners)


def _group_charge(text: pa.Array, width: int, append_eos: bool) -> _GroupCharge:
    lengths = pc.binary_length(text).to_pylist()
    if any(size is None or size <= 0 for size in lengths):
        raise PackAdmissionError("Rejected raw documents change the BFD group boundaries")
    batches = []
    start = largest = current = 0
    for index, size in enumerate(lengths):
        if current and current + size > _ENCODE_BATCH_BYTES:
            batches.append((start, index))
            largest = max(largest, current)
            start, current = index, 0
        current += size
    batches.append((start, len(text)))
    largest = max(largest, current)

    # The pinned ByteLevel backend inserts no bytes. Every token consumes at least
    # one byte, and only the configured EOS can add an ID.
    tokens = sum(min(size + append_eos, width) for size in lengths)
    output = 4 * (tokens + 3 * len(text) + 2)
    # Allow for wide Python strings, capped chunks plus their concatenation,
    # native packer workspace, and one complete Rust encoding batch.
    active = _arrow_bytes((text,)) + 4 * sum(lengths) + 256 * len(text) + 2 * output + 512 * largest
    return _GroupCharge(tuple(batches), active, output)


def _pack_held_group(
    pack: Callable[[pa.Array, tuple[tuple[int, int], ...]], pa.Table],
    input_owner: list[pa.Array],
    batches: tuple[tuple[int, int], ...],
) -> pa.Table:
    # The executor's work item can outlive Future completion. It must not retain the input.
    return pack(input_owner.pop(), batches)


def publish_packed_groups(
    groups: Iterable[pa.Array],
    pool: ThreadPoolExecutor,
    pack: Callable[[pa.Array, tuple[tuple[int, int], ...]], pa.Table],
    publish: Callable[[pa.Table], None],
    *,
    window: int,
    width: int,
    append_eos: bool,
) -> None:
    """Release working memory on completion and keep output credits until ordered writes."""
    pending: dict[Future, tuple[int, _GroupCharge]] = {}
    ready: dict[int, tuple[pa.Table, int]] = {}
    active_bytes = output_bytes = next_write = 0

    def consume(completed: set[Future]) -> None:
        nonlocal active_bytes, output_bytes, next_write
        for future in completed:
            ordinal, charge = pending.pop(future)
            table = future.result()
            used = _arrow_bytes(batch for column in table.columns for batch in column.chunks)
            if used > charge.output_bytes:
                raise PackAdmissionError("Native BFD exceeded the packed output reservation")
            active_bytes -= charge.active_bytes
            output_bytes += used - charge.output_bytes
            ready[ordinal] = (table, used)
        while next_write in ready:
            table, used = ready.pop(next_write)
            publish(table)
            output_bytes -= used
            next_write += 1

    try:
        for ordinal, text in enumerate(groups):
            charge = _group_charge(text, width, append_eos)
            if charge.active_bytes > _ACTIVE_BYTES or charge.output_bytes > _OUTPUT_BYTES:
                raise PackAdmissionError("A document group exceeds the native text packing budget")
            consume({future for future in pending if future.done()})
            while (
                len(pending) + len(ready) == window
                or active_bytes + charge.active_bytes > _ACTIVE_BYTES
                or output_bytes + charge.output_bytes > _OUTPUT_BYTES
            ):
                consume(wait(pending, return_when=FIRST_COMPLETED).done)
            future = pool.submit(_pack_held_group, pack, [text], charge.batches)
            pending[future] = ordinal, charge
            active_bytes += charge.active_bytes
            output_bytes += charge.output_bytes
            del future, text
        while pending:
            consume(wait(pending, return_when=FIRST_COMPLETED).done)
    finally:
        for future in pending:
            future.cancel()
