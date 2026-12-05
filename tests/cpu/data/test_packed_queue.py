import threading
from concurrent.futures import Future, ThreadPoolExecutor

import pyarrow as pa
import pytest

from halo.data.preprocessed import packed_queue
from halo.data.preprocessed.packed_queue import PackAdmissionError, publish_packed_groups


def _table(ordinal):
    return pa.table(
        {
            "input_ids": pa.array([[ordinal]], type=pa.list_(pa.int32())),
            "seq_lengths": pa.array([[1]], type=pa.list_(pa.int32())),
        }
    )


def _ordinal(table):
    return table["input_ids"][0].as_py()[0]


def test_completed_tail_releases_working_credits_before_the_head_is_written(monkeypatch):
    groups = [pa.array([str(i)]) for i in range(4)]
    plan = packed_queue._group_charge(groups[0], 4096, True)
    monkeypatch.setattr(packed_queue, "_ACTIVE_BYTES", 2 * plan.active_bytes)
    third_started = threading.Event()
    published = []

    def pack(text, batches):
        ordinal = int(text[0].as_py())
        assert batches == ((0, 1),)
        if ordinal == 0:
            assert third_started.wait(5), "the tail kept its working credits behind the head"
        elif ordinal == 2:
            assert published == []
            third_started.set()
        return _table(ordinal)

    with ThreadPoolExecutor(max_workers=2) as pool:
        publish_packed_groups(
            groups, pool, pack, lambda table: published.append(_ordinal(table)), window=4, width=4096, append_eos=True
        )
    assert published == [0, 1, 2, 3]


def test_completed_tail_keeps_output_credit_until_its_ordered_write(monkeypatch):
    groups = [pa.array([str(i) + "a" * 27]) for i in range(3)]
    plan = packed_queue._group_charge(groups[0], 4096, True)
    monkeypatch.setattr(packed_queue, "_OUTPUT_BYTES", 2 * plan.output_bytes)
    head_can_finish = threading.Event()
    started = []
    published = []
    real_wait = packed_queue.wait

    def wait_with_probe(pending, **kwargs):
        if len(pending) == 1 and not head_can_finish.is_set():
            assert sorted(started) == [0, 1]
            head_can_finish.set()
        return real_wait(pending, **kwargs)

    def pack(text, batches):
        ordinal = int(text[0].as_py()[0])
        started.append(ordinal)
        if ordinal == 0:
            assert head_can_finish.wait(5), "the tail's held output did not block another group"
        return _table(ordinal)

    monkeypatch.setattr(packed_queue, "wait", wait_with_probe)
    with ThreadPoolExecutor(max_workers=2) as pool:
        publish_packed_groups(
            groups, pool, pack, lambda table: published.append(_ordinal(table)), window=4, width=4096, append_eos=True
        )
    assert published == [0, 1, 2]


def test_group_admission_charges_the_full_owner_of_a_small_slice(monkeypatch):
    backed = pa.array(["a" * 200_000, "b"]).slice(1)
    tight = pa.array(["b"])
    assert backed.nbytes == tight.nbytes
    tight_charge = packed_queue._group_charge(tight, 4096, True)
    monkeypatch.setattr(packed_queue, "_ACTIVE_BYTES", tight_charge.active_bytes)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(PackAdmissionError, match="exceeds the native text packing budget"):
            publish_packed_groups(
                [backed],
                pool,
                lambda *_: pytest.fail("the large owner was dispatched"),
                lambda _: pytest.fail("the large owner was published"),
                window=2,
                width=4096,
                append_eos=True,
            )


def test_worker_failure_cancels_pending_work_before_any_publication():
    pending = []

    class ControlledPool:
        def submit(self, *args):
            future = Future()
            pending.append(future)
            if len(pending) == 2:
                pending[0].set_exception(RuntimeError("worker failed"))
            return future

    with pytest.raises(RuntimeError, match="worker failed"):
        publish_packed_groups(
            [pa.array(["a"])] * 3,
            ControlledPool(),
            lambda *_: pytest.fail("only prepare the futures"),
            lambda _: pytest.fail("a failed sequence was published"),
            window=4,
            width=4096,
            append_eos=True,
        )
    assert len(pending) == 2
    assert pending[1].cancelled()


def test_packed_result_must_fit_the_reservation_before_publication():
    oversized = pa.table(
        {
            "input_ids": pa.array([[0] * 10000, [1]], type=pa.list_(pa.int32())),
            "seq_lengths": pa.array([[10000], [1]], type=pa.list_(pa.int32())),
        }
    ).slice(1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(PackAdmissionError, match="exceeded the packed output reservation"):
            publish_packed_groups(
                [pa.array(["a"])],
                pool,
                lambda *_: oversized,
                lambda _: pytest.fail("the oversized result was published"),
                window=2,
                width=4096,
                append_eos=True,
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
