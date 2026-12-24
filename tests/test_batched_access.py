"""Batched memory access of read_value/write_value (used by SerialTarget),
tested on the local target"""
from typing import Any
import pytest
import copapy as cp
from copapy._serial import merge_ranges


class CountingTarget(cp.Target):
    """Local target that reads like SerialTarget: all ranges at once"""
    _batch_reads = True

    def __init__(self) -> None:
        super().__init__()
        self.reads: list[list[tuple[int, int]]] = []
        self.sends = 0

    def _read_mems(self, ranges: list[tuple[int, int]]) -> list[bytes]:
        self.reads.append(ranges)
        return super()._read_mems(ranges)

    def _send(self, dw: Any) -> None:
        self.sends += 1
        super()._send(dw)


def test_merge_ranges() -> None:
    assert merge_ranges([]) == []
    assert merge_ranges([(8, 4), (0, 4), (4, 4)]) == [(0, 12)]
    assert merge_ranges([(0, 4), (0, 4), (2, 1)]) == [(0, 4)]
    assert merge_ranges([(0, 4), (20, 4)]) == [(0, 4), (20, 4)]
    assert merge_ranges([(0, 4), (20, 4)], gap=16) == [(0, 24)]
    assert merge_ranges([(0, 4), (21, 4)], gap=16) == [(0, 4), (21, 4)]
    assert merge_ranges([(0, 16), (4, 4)]) == [(0, 16)]


def test_batched_read_write() -> None:
    a = cp.value(1.5)
    b = cp.value(2)
    v = cp.vector([cp.value(float(i)) for i in range(5)])
    arr = cp.array([1.0, 2.0, 3.0])
    r1 = a * 2.0 + b
    r2 = v * a
    r3 = arr * a
    c = cp.cxvalue(a, r1)
    r4 = b > 1
    outputs = (r1, r2, r3, c, r4)

    tg = CountingTarget()
    tg.compile(*outputs)
    tg.run()
    ref = cp.Target()
    ref.compile(*outputs)
    ref.run()

    query: Any = [r1, {'v': r2, 'arr': r3}, (r4, 3.0)]
    tg.reads.clear()
    result = tg.read_value(query)
    assert len(tg.reads) == 1  # one batched read for all values
    expected = ref.read_value(query)
    assert result[0] == expected[0]
    assert list(result[1]['v']) == list(expected[1]['v'])
    assert result[1]['arr'] == expected[1]['arr']
    assert result[2] == expected[2] == [True, 3.0]
    assert tg.read_value(c) == ref.read_value(c) == complex(1.5, 5.0)
    assert tg._read_cache is None

    tg.sends = 0
    tg.write_value([a, v, arr], [3.0, [9.0] * 5, [4.0, 5.0, 6.0]])
    assert tg.sends == 1  # one command stream for all values
    tg.run()
    assert tg.read_value(r2).values == pytest.approx([27.0] * 5)  # pyright: ignore[reportUnknownMemberType]
    assert tg.read_value(r3) == pytest.approx([12.0, 15.0, 18.0])  # pyright: ignore[reportUnknownMemberType]


def test_write_value_is_atomic() -> None:
    a = cp.value(1.0)
    b = cp.value(2.0)
    tg = CountingTarget()
    tg.compile(a + b)
    tg.run()
    tg.sends = 0
    with pytest.raises(AssertionError):
        tg.write_value([a, b], [5.0, [1.0, 2.0]])  # second value invalid
    assert tg.sends == 0
    assert tg.read_value(a) == 1.0


@pytest.mark.parametrize('batched', [False, True])
def test_read_complex_in_sequence(batched: bool) -> None:
    a = cp.value(1.5)
    c = cp.cxvalue(a, a * 2.0)
    t = cp.cxtensor(cp.vector([a, a + 1.0]), cp.vector([a * 3.0, a - 1.0]))
    tg = CountingTarget() if batched else cp.Target()
    tg.compile(c, t)
    tg.run()
    res_c, res_t = tg.read_value([c, t])
    assert type(res_c) is complex and res_c == complex(1.5, 3.0)
    assert isinstance(res_t, cp.cxtensor)
    assert all(type(x) is float for x in res_t.real.values + res_t.imag.values)
    assert res_t.real.values == (1.5, 2.5)
    assert res_t.imag.values == (4.5, 0.5)
