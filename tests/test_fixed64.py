"""Tests of the fixed-point numbers (cp.fixed64): exact results against a
Python reference of the conversions and operations"""
import math
import random
import struct
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

import copapy as cp
from copapy._fixed64 import raw_from_number

SCALE = 1 << 32
RAW_MIN, RAW_MAX = -(1 << 63), (1 << 63) - 1


def f32(x: float) -> float:
    """x rounded to float32"""
    return float(struct.unpack('<f', struct.pack('<f', x))[0])


def f32_bits(bits: int) -> float:
    return float(struct.unpack('<f', struct.pack('<I', bits))[0])


def ref_from_float(d: float) -> int:
    """Counts of the float32 d: rounded to nearest even, saturating, nan -> 0"""
    if math.isnan(d):
        return 0
    if math.isinf(d) or abs(d) >= 2.0 ** 31:
        return RAW_MAX if d > 0 else -RAW_MAX
    return round(Fraction(d) * SCALE)


def ref_add(x: int, d: float) -> int:
    return min(max(x + ref_from_float(d), RAW_MIN), RAW_MAX)


def ref_to_f32(q: Fraction) -> float:
    """Exact rational rounded to float32 (nearest even), for 2^-32 <= |q| < 2^65"""
    if q == 0:
        return 0.0
    a = abs(q)
    e = math.floor(math.log2(a))
    while Fraction(2) ** e > a:
        e -= 1
    while Fraction(2) ** (e + 1) <= a:
        e += 1
    m = round(a / Fraction(2) ** (e - 23))  # 24 significant bits, half even
    r = float(m * Fraction(2) ** (e - 23))
    return -r if q < 0 else r


def ref_subf(a: int, b: int) -> float:
    return ref_to_f32(Fraction(a - b, SCALE))


def saturate(x: int) -> int:
    return min(max(x, RAW_MIN), RAW_MAX)


def wrap32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= 1 << 31 else x


def evaluate(*exprs: Any) -> list[Any]:
    tg = cp.Target()
    tg.compile(*exprs)
    tg.run()
    return [tg.read_value(e) for e in exprs]


def float_cases(rng: random.Random, n: int) -> list[float]:
    """float32 values: special values, ties of the rounding at 2^-32, the
    saturation limit and random bit patterns"""
    cases = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0 ** -32, 2.0 ** -33, 3 * 2.0 ** -33, 5 * 2.0 ** -33, 2.0 ** -34,
             -(2.0 ** -33), 2.0 ** -149, 2.0 ** -126, f32(0.1), f32(-0.1), f32(6378137.0), f32(1e-7),
             2.0 ** 31, -(2.0 ** 31), f32_bits(0x4EFFFFFF), f32_bits(0xCEFFFFFF), math.inf, -math.inf, math.nan,
             f32_bits(0x7F800001), 2.0 ** 100, -(2.0 ** 100)]
    while len(cases) < n:
        bits = rng.getrandbits(32)
        if rng.random() < 0.5:
            # Exponents around the resolution of 2^-32 (ties and rounding)
            bits = (bits & 0x807FFFFF) | (rng.randint(80, 160) << 23)
        cases.append(f32_bits(bits))
    return cases


def raw_cases(rng: random.Random, n: int) -> list[int]:
    cases = [0, 1, -1, RAW_MIN, RAW_MAX, RAW_MIN + 1, RAW_MAX - 1, SCALE, -SCALE, 0x7FFFFFFF, 0x80000000,
             0xFFFFFFFF, -0x80000000, (5 << 32) | 0xFFFFFFFF, (-5 << 32) | 0x80000000]
    while len(cases) < n:
        bits = rng.choice([64, 63, 40, 33, 32, 20])
        cases.append(rng.randrange(-(1 << (bits - 1)), 1 << (bits - 1)))
    return cases


def test_host_conversion() -> None:
    assert raw_from_number(3) == 3 << 32
    assert raw_from_number(-2.5) == -5 << 31
    assert raw_from_number(2.0 ** -33) == 0  # Tie to even
    assert raw_from_number(3 * 2.0 ** -33) == 2
    assert raw_from_number(Fraction(1, 3)) == round(Fraction(SCALE, 3))
    assert raw_from_number('6378137.0001') == round(Fraction('6378137.0001') * SCALE)
    assert raw_from_number(Decimal('-0.1')) == round(Fraction('-0.1') * SCALE)
    assert raw_from_number(0.1) == round(Fraction(0.1) * SCALE)  # float64 exactly
    assert raw_from_number(-(2 ** 31)) == RAW_MIN
    with pytest.raises(OverflowError):
        raw_from_number(2 ** 31)
    with pytest.raises(ValueError):
        raw_from_number(math.nan)
    with pytest.raises(TypeError):
        raw_from_number(True)

    f = cp.fixed64([[1, 2.5], ['0.25', Fraction(-1, 4)]])
    assert f.shape == (2, 2)
    assert f.tolist() == [[1.0, 2.5], [0.25, -0.25]]
    assert f.raw == [[SCALE, 5 << 31], [SCALE >> 2, -SCALE >> 2]]
    assert float(cp.fixed64(-3.75)) == -3.75
    assert cp.fixed64.from_raw([1, -1]).fractions() == [Fraction(1, SCALE), Fraction(-1, SCALE)]


def test_from_float_exact() -> None:
    rng = random.Random(1)
    ds = float_cases(rng, 2000)
    f = cp.fixed64(cp.array(ds, 'float'))
    s = cp.fixed64(cp.value(f32(-1234.5678)))
    res, res_s = evaluate(f, s)
    assert res.raw == [ref_from_float(d) for d in ds]
    assert res_s.raw == ref_from_float(f32(-1234.5678))


def test_from_int() -> None:
    ns = [0, 1, -1, 2 ** 31 - 1, -(2 ** 31), 6378137]
    f = cp.fixed64(cp.vector([cp.value(n) for n in ns]))
    s = cp.fixed64(cp.value(-7))
    res, res_s = evaluate(f, s)
    assert res.raw == [n << 32 for n in ns]
    assert res_s.raw == -7 << 32


def test_add_float_exact() -> None:
    rng = random.Random(2)
    xs = raw_cases(rng, 1500)
    ds = float_cases(rng, len(xs))
    rng.shuffle(ds)
    s = cp.fixed64.from_raw(xs) + cp.array(ds, 'float')
    m = cp.fixed64.from_raw(xs) - cp.array(ds, 'float')
    res, res_m = evaluate(s, m)
    assert res.raw == [ref_add(x, d) for x, d in zip(xs, ds)]
    assert res_m.raw == [ref_add(x, -d) for x, d in zip(xs, ds)]


def pair_cases(rng: random.Random) -> tuple[list[int], list[int]]:
    """Operands incl. sums and differences out of the range"""
    a = raw_cases(rng, 1500)
    b = raw_cases(rng, len(a))
    rng.shuffle(b)
    a += [RAW_MAX, RAW_MIN, RAW_MAX, RAW_MIN, 0, 5 << 32, (5 << 32) + 1, 0xFFFFFFFF, -1]
    b += [RAW_MIN, RAW_MAX, RAW_MAX, RAW_MIN, RAW_MIN, (5 << 32) + 1, 5 << 32, 1, 1]
    return a, b


def test_add_sub_exact() -> None:
    a, b = pair_cases(random.Random(3))
    fa, fb = cp.fixed64.from_raw(a), cp.fixed64.from_raw(b)
    s, d, n = fa + fb, fa - fb, -fa
    assert isinstance(s, cp.fixed64) and isinstance(d, cp.fixed64) and isinstance(n, cp.fixed64)
    # The same operand twice
    res_s, res_d, res_n, res_2a, res_0 = evaluate(s, d, n, fa + fa, fa - fa)
    assert res_s.raw == [saturate(x + y) for x, y in zip(a, b)]
    assert res_d.raw == [saturate(x - y) for x, y in zip(a, b)]
    assert res_n.raw == [saturate(-x) for x in a]
    assert res_2a.raw == [saturate(2 * x) for x in a]
    assert res_0.raw == [0] * len(a)


def test_sub_to_float_exact() -> None:
    a, b = pair_cases(random.Random(3))
    d = cp.fixed64.from_raw(a).sub_to_float(cp.fixed64.from_raw(b))
    s = cp.fixed64('0.3').sub_to_float(0.1)  # The number is converted exactly
    res, res_s = evaluate(d, s)
    assert list(res.values) == [ref_subf(x, y) for x, y in zip(a, b)]
    assert res_s.item() == ref_subf(raw_from_number('0.3'), raw_from_number(0.1))
    with pytest.raises(TypeError):
        cp.fixed64(1).sub_to_float('1')


@pytest.mark.parametrize('shape', [(), (1,), (3,), (2, 3), (2, 1, 2)])
def test_result_types(shape: tuple[int, ...]) -> None:
    """Results that are no fixed64 are a tensor of the shape of the numbers for
    all shapes, also if they are read from the target"""
    n = math.prod(shape)
    a = cp.fixed64(cp.array([cp.value(1.5 + i) for i in range(n)]).reshape(*shape) if shape else cp.value(1.5))
    b = cp.fixed64(1)
    assert a.shape == shape
    d = a.sub_to_float(b)
    results = [d, a.to_float(), a.to_scaled_int(10), a < b, a <= b, a > b, a >= b, a == b, a != b, cp.grad((d * d).sum(), a)]
    expected: list[list[Any]] = [[0.5 + i for i in range(n)], [1.5 + i for i in range(n)], [15 + 10 * i for i in range(n)],
                                 *[[r] * n for r in (False, False, True, True, False, True)], [1.0 + 2 * i for i in range(n)]]
    for r, res, ref in zip(results, evaluate(*results), expected, strict=True):
        assert isinstance(r, cp.tensor) and isinstance(res, cp.tensor)
        assert r.shape == res.shape == shape
        assert list(res.values) == ref


def test_use_of_results() -> None:
    """Results as condition (single numbers) and as vector"""
    a, b = cp.fixed64([1, 4, 8]), cp.fixed64([0, 0, 0])
    res = evaluate(cp.iif((a[0] > b[0]).item(), 1.0, 2.0), cp.iif((a[0] < b[0]).item(), a, b),
                   cp.vector(a.sub_to_float(b)).magnitude(), cp.fixed64(1) + a[1].to_float())
    assert res[0] == 1.0 and res[1].tolist() == [0.0, 0.0, 0.0] and res[2] == 9.0 and res[3].tolist() == 5.0


def test_operands_converted_exactly() -> None:
    """a + x is a + fixed64(x) for all types of x"""
    a = cp.fixed64(['1000000.1', -3])
    n = 2 ** 24 + 1  # No float32
    x: Any
    for x in (0.1, n, Fraction(1, 3), Decimal('0.1'), [0.1, n], cp.vector([0.1, 0.2]), cp.value(n), cp.value(0.1),
              cp.vector([cp.value(n), cp.value(-n)]), cp.vector([cp.value(0.1), cp.value(0.2)]), [cp.value(0.1), 2],
              cp.array([n, -n]), cp.array([0.1, 0.2])):
        fx = cp.fixed64(x)
        add, radd, sub, rsub, ref, ref_a = evaluate(a + x, x + a, a - x, x - a, fx, a)
        xs = ref.raw if fx.shape else [ref.raw] * 2
        assert add.raw == radd.raw == [r + y for r, y in zip(ref_a.raw, xs)], x
        assert sub.raw == [r - y for r, y in zip(ref_a.raw, xs)], x
        assert rsub.raw == [y - r for r, y in zip(ref_a.raw, xs)], x
        assert evaluate(a.sub_to_float(x))[0].values == cp.vector(
            ref_subf(r, y) for r, y in zip(ref_a.raw, xs)).values, x
    assert (a + 0) is a and (a - 0.0) is a
    assert evaluate(sum([cp.fixed64(1), cp.fixed64('0.5')]))[0].raw == 3 << 31
    with pytest.raises(OverflowError):
        a + 2 ** 31  # noqa: B018


def test_mixed_sequences_exact() -> None:
    """A float value does not reduce the precision of the other elements"""
    n = 2 ** 24 + 1  # No float32
    x = [cp.value(0.1), 4000000.0001, cp.value(n), n, '0.1', Fraction(1, 3)]
    f = cp.fixed64(x)
    g = cp.fixed64([[cp.value(n), 2.5], [Decimal('0.1'), -n]])  # No float value
    res, res_g, res_add = evaluate(f, g, cp.fixed64(1) + x)
    expected = [ref_from_float(f32(0.1)), raw_from_number(4000000.0001), n << 32, n << 32,
                raw_from_number('0.1'), raw_from_number(Fraction(1, 3))]
    assert res.raw == expected
    assert res_g.raw == [[n << 32, 5 << 31], [raw_from_number('0.1'), -n << 32]]
    assert res_add.raw == [SCALE + r for r in expected]


def test_nan_and_range_of_floats() -> None:
    """Documented conversion of nan (0) and of floats outside of the range"""
    nan, big = cp.value(math.nan), cp.value(3e9)
    res, eq, sat = evaluate(cp.fixed64(3) + nan, cp.fixed64(0) == nan, cp.fixed64(big))
    assert res.raw == 3 << 32
    assert eq.item() == True  # noqa: E712
    assert sat.raw == RAW_MAX
    with pytest.raises(OverflowError):
        cp.fixed64(1) < 3e9  # noqa: B015


def test_same_numbers_share_memory() -> None:
    """fixed64(a) is a, also if a was not used before"""
    a = cp.fixed64(1.0)
    b = cp.fixed64(a)
    x, y = a.to_float(), b.to_float()
    tg = cp.Target()
    tg.compile(x, y)
    tg.write_value(a, 7)
    tg.run()
    assert (tg.read_value(x).item(), tg.read_value(y).item()) == (7.0, 7.0)


def test_numpy_operands() -> None:
    p = cp.fixed64([1.0, 3.0])
    x: Any
    for x in (np.float32(0.5), np.float64(0.5), np.int64(2)):
        y = raw_from_number(x)
        results = [p + x, x + p, p - x, x - p]
        assert all(isinstance(r, cp.fixed64) and r.shape == (2,) for r in results)
        res = [r.raw for r in evaluate(*results)]
        a, b = SCALE, 3 * SCALE
        assert res == [[a + y, b + y], [a + y, b + y], [a - y, b - y], [y - a, y - b]]
    with pytest.raises(TypeError):
        np.array([1.0, 2.0]) + p  # noqa: B018


def test_minimum_maximum_clamp() -> None:
    a, b = pair_cases(random.Random(6))
    a, b = a[-200:], b[-200:]
    fa, fb = cp.fixed64.from_raw(a), cp.fixed64.from_raw(b)
    lo, hi = evaluate(cp.minimum(fa, fb), cp.maximum(fa, fb))
    assert lo.raw == [min(x, y) for x, y in zip(a, b)]
    assert hi.raw == [max(x, y) for x, y in zip(a, b)]

    # Scalars, numbers, broadcasting and tensors
    one, two = cp.fixed64(1), cp.fixed64(2)
    m = cp.fixed64([[1, 5], [3, -2]])
    results = evaluate(cp.minimum(one, two), cp.minimum(two, one), cp.maximum(one, two), cp.maximum(two, one),
                       cp.minimum(1.5, two), cp.maximum(cp.value(2.5), two), cp.clamp(cp.fixed64(5), 0, 1),
                       cp.clamp(cp.fixed64('0.3'), 0, 1), cp.clamp(m, 0, two), cp.minimum(m, cp.vector([2, 4])))
    assert [r.raw for r in results[:8]] == [raw_from_number(x) for x in (1, 1, 2, 2, 1.5, 2.5, 1, '0.3')]
    assert results[8].tolist() == [[1.0, 2.0], [2.0, 0.0]]
    assert results[9].tolist() == [[1.0, 4.0], [2.0, -2.0]]


def test_to_float() -> None:
    rng = random.Random(4)
    xs = raw_cases(rng, 500)
    f = cp.fixed64.from_raw(xs).to_float()
    s = cp.fixed64(-0.3).to_float()
    res, res_s = evaluate(f, s)
    assert list(res.values) == [ref_to_f32(Fraction(x, SCALE)) for x in xs]
    assert res_s.item() == ref_to_f32(Fraction(raw_from_number(-0.3), SCALE))


def test_comparisons() -> None:
    rng = random.Random(5)
    a = raw_cases(rng, 300)
    b = [x + rng.choice([-1, 0, 1, 1 << 31, -(1 << 31), 1 << 32]) for x in a]
    b = [min(max(y, RAW_MIN), RAW_MAX) for y in b]
    fa, fb = cp.fixed64.from_raw(a), cp.fixed64.from_raw(b)
    results = evaluate(fa < fb, fa <= fb, fa > fb, fa >= fb, fa == fb, fa != fb)
    for res, op in zip(results, ['lt', 'le', 'gt', 'ge', 'eq', 'ne']):
        expected = [{'lt': x < y, 'le': x <= y, 'gt': x > y, 'ge': x >= y, 'eq': x == y, 'ne': x != y}[op]
                    for x, y in zip(a, b)]
        assert list(res.values) == expected, op

    # Scalars and numbers
    t = cp.fixed64(cp.value(2.5))
    results = evaluate(t > 2.5, t >= 2.5, t < 3, cp.value(2.0) < t, t == cp.fixed64('2.5'))
    assert [r.item() for r in results] == [False, True, True, True, True]


@pytest.mark.parametrize('scale', [1, 2, 3, 10, 100, 1000, 7919, 32767, 10 ** 7, 2 ** 24 - 3, 2 ** 24])
def test_from_scaled_int(scale: int) -> None:
    rng = random.Random(scale)
    ns = [0, 1, -1, scale - 1, -scale + 1, scale, -scale, scale // 2, -(scale // 2), (scale + 1) // 2,
          2 ** 31 - 1, -(2 ** 31)] + [rng.randrange(-(2 ** 31), 2 ** 31) for _ in range(300)]
    f = cp.fixed64.from_scaled_int(cp.vector([cp.value(n) for n in ns]), scale)
    s = cp.fixed64.from_scaled_int(cp.value(ns[-1]), scale)
    res, res_s = evaluate(f, s)
    assert res.shape == (len(ns),) and res_s.shape == ()
    assert res_s.raw == res.raw[-1]
    assert max(abs(x - Fraction(n, scale)) for x, n in zip(res.fractions(), ns)) < Fraction(1, 10 ** 7)
    if scale & (scale - 1) == 0:
        assert res.fractions() == [Fraction(n, scale) for n in ns]  # Exact for powers of 2

    # Python ints are rounded once
    assert cp.fixed64.from_scaled_int(ns, scale).raw == [round(Fraction(n * SCALE, scale)) for n in ns]


def test_from_scaled_int_geo() -> None:
    """Positions of a GNSS receiver: the resolution of the ints is preserved"""
    ecef_cm = [417742163, 85536981, 472784375]
    llh = [481371540, -1799999999, 1800000000]  # 1e-7 deg
    pos = cp.fixed64.from_scaled_int(cp.array(ecef_cm), 100)
    deg = cp.fixed64.from_scaled_int([cp.value(n) for n in llh], 10 ** 7)
    back = pos.to_scaled_int(100)
    back_deg = deg.to_scaled_int(10 ** 7)
    step = cp.fixed64.from_scaled_int(cp.value(ecef_cm[0] + 1), 100).sub_to_float(pos[0])
    res, res_deg, res_back, res_back_deg, res_step = evaluate(pos, deg, back, back_deg, step)
    assert res.tolist() == pytest.approx([n / 100 for n in ecef_cm], rel=0, abs=1e-7)  # pyright: ignore[reportUnknownMemberType]
    assert [round(x * 10 ** 7) for x in res_deg.fractions()] == llh
    assert list(res_back.values) == ecef_cm
    assert list(res_back_deg.values) == llh
    assert res_step.item() == pytest.approx(0.01, abs=2e-7)  # pyright: ignore[reportUnknownMemberType]


def test_from_scaled_int_numbers() -> None:
    """Numbers are checked for the range of the result, not of an int32"""
    n = 2 ** 33  # No int32
    assert cp.fixed64.from_scaled_int([-(2 ** 31), 2 ** 31 - 1], 1).raw == [RAW_MIN, (2 ** 31 - 1) << 32]
    res, = evaluate(cp.fixed64.from_scaled_int([[cp.value(-200)], [n]], 100))
    assert res.raw == [[-2 << 32], [round(Fraction(n * SCALE, 100))]]
    for k in (2 ** 31, [cp.value(1), 2 ** 40]):
        with pytest.raises(OverflowError):
            cp.fixed64.from_scaled_int(k, 1)


@pytest.mark.parametrize('scale', [1, 2, 3, 10, 100, 1000, 7919, 32767, 32768, 32769, 65536, 10 ** 6, 5 * 10 ** 6,
                                   10 ** 7, 2 ** 24 - 1, 2 ** 24])
def test_to_scaled_int(scale: int) -> None:
    rng = random.Random(scale)
    xs = raw_cases(rng, 300)
    # Around the ties of the rounding
    xs += [((2 * k + 1) * SCALE + 2 * scale - 1) // (2 * scale) - i for k in range(-20, 20) for i in (0, 1)]
    ns = [rng.randrange(-(2 ** 31), 2 ** 31) for _ in range(300)]
    u = cp.fixed64.from_raw(xs).to_scaled_int(scale)
    us = cp.fixed64.from_raw(xs[7]).to_scaled_int(scale)
    back = cp.fixed64.from_scaled_int(cp.vector([cp.value(n) for n in ns]), scale).to_scaled_int(scale)
    res_u, res_us, res_back = evaluate(u, us, back)
    expected = [wrap32((2 * x * scale + SCALE) // (2 * SCALE)) for x in xs]
    assert list(res_u.values) == expected
    assert res_us.item() == expected[7]
    if scale <= 5 * 10 ** 6 or scale == 10 ** 7:
        assert list(res_back.values) == ns
    else:
        assert max(abs(wrap32(x - n)) for x, n in zip(res_back.values, ns, strict=True)) <= 2


def test_scaled_int_errors() -> None:
    for scale in (0, -1, 2 ** 24 + 1, 100.0, True):
        with pytest.raises(ValueError):
            cp.fixed64.from_scaled_int(cp.value(1), scale)  # type: ignore[arg-type]
    for scale in (0, 2 ** 24 + 1):
        with pytest.raises(ValueError):
            cp.fixed64(1.0).to_scaled_int(scale)
    for n in (cp.value(1.0), 1.0, cp.value(True), True, '1'):
        with pytest.raises(TypeError):
            cp.fixed64.from_scaled_int(n, 100)


def test_select() -> None:
    c = cp.value(1)
    a = cp.fixed64.from_raw([RAW_MAX, -5, 0x80000000])
    b = cp.fixed64.from_raw([RAW_MIN, 7, -1])
    r1 = cp.iif(c > 0, a, b)
    r2 = cp.iif(c < 0, a, b)
    r3 = cp.iif(c < 0, a, 1.5)  # The number is converted to fixed64
    assert isinstance(r3, cp.fixed64)
    res1, res2, res3 = evaluate(r1, r2, r3)
    assert res1.raw == a.raw
    assert res2.raw == b.raw
    assert res3.raw == [3 << 31] * 3
    assert cp.iif(1, a, b) is a  # Constant condition


def test_broadcast_and_index() -> None:
    p = cp.fixed64([10.0, 20.0, 30.0])
    v = cp.value(0.5)
    moved = p + v
    moved2 = cp.fixed64(100.0) + cp.vector([cp.value(1.0), cp.value(2.0)])
    moved3 = cp.vector([cp.value(1.0), cp.value(2.0), cp.value(3.0)]) + p
    moved4 = 1.0 + p
    grid = cp.fixed64([[1.0, 2.0], [3.0, 4.0]]) + cp.vector([cp.value(0.25), cp.value(0.5)])
    items = [p[0], p[-1], p[1:], grid[1], grid[0, 1]]
    results = evaluate(moved, moved2, moved3, moved4, grid, *items)
    assert results[0].tolist() == [10.5, 20.5, 30.5]
    assert results[1].tolist() == [101.0, 102.0]
    assert results[2].tolist() == [11.0, 22.0, 33.0]
    assert results[3].tolist() == [11.0, 21.0, 31.0]
    assert results[4].tolist() == [[1.25, 2.5], [3.25, 4.5]]
    assert [r.tolist() for r in results[5:]] == [10.0, 30.0, [20.0, 30.0], [3.25, 4.5], 2.5]
    assert len(p) == 3 and p.ndim == 1 and p.size == 3


def test_index_known_numbers() -> None:
    """Elements of numbers known at trace time (e.g. of a result) are known"""
    res, = evaluate(cp.fixed64([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) + cp.value(0.5))
    ref = np.array(res.tolist())
    assert float(res[1, 0]) == 4.5
    for key in (0, -1, slice(None), (slice(None), 1), (1, slice(None, None, 2)), (slice(None, None, -1), slice(1, None))):
        assert res[key].tolist() == ref[key].tolist(), key
    assert [r.tolist() for r in res] == ref.tolist()
    with pytest.raises(TypeError):
        res[cp.value(0)].tolist()

    # Elements are still connected to the variable
    p = cp.fixed64([1.0, 2.0])
    x = p[1].to_float()
    tg = cp.Target()
    tg.compile(x)
    tg.write_value(p, [3.0, 4.0])
    tg.run()
    assert tg.read_value(x).item() == 4.0


def test_combine_numbers() -> None:
    """Sequences of fixed64 (scalars and arrays), numbers, values and vectors"""
    a = cp.fixed64(['4000000.0001', 2]) + cp.value(0.5)
    p = cp.fixed64([1, '0.1'])
    n = 2 ** 24 + 1  # No float32
    mixed = cp.fixed64([a[0], p[1], cp.value(0.25), cp.value(n), '0.3'])
    stacked = cp.fixed64([a, p, [3, cp.value(4.0)], cp.vector([5, 6]), cp.array([0.5, 1.5])])
    added = a + [p[1], 1]
    res_a, res, res_stacked, res_added = evaluate(a, mixed, stacked, added)
    half = SCALE // 2
    raw_a = [raw_from_number('4000000.0001') + half, 2 * SCALE + half]
    assert res_a.raw == raw_a
    assert res.raw == [raw_a[0], raw_from_number('0.1'), SCALE // 4, n << 32, raw_from_number('0.3')]
    assert res_stacked.raw == [raw_a, p.raw, [3 << 32, 4 << 32], [5 << 32, 6 << 32], [half, 3 * half]]
    assert res_added.raw == [raw_a[0] + raw_from_number('0.1'), raw_a[1] + SCALE]

    # Results on the host
    assert cp.fixed64([res_a[1], res[2], 7]).raw == [raw_a[1], SCALE // 4, 7 << 32]
    with pytest.raises(TypeError):
        cp.fixed64([a[0], p[1]]).tolist()  # Not known at trace time
    with pytest.raises(ValueError):
        cp.fixed64([a, p[0]])
    with pytest.raises(TypeError):
        cp.fixed64([p[0], True])
    with pytest.raises(TypeError):
        cp.fixed64.from_scaled_int([p[0], 1], 100)


def test_combined_numbers_are_connected() -> None:
    """The variables are still changed by write_value, also if all are known"""
    lat, lon = cp.fixed64('48.1'), cp.fixed64('11.5')
    pos = cp.fixed64([lat, lon, 520])
    assert pos.raw == [raw_from_number(x) for x in ('48.1', '11.5', 520)]
    d = pos.sub_to_float([0, 0, 0])
    tg = cp.Target()
    tg.compile(d)
    tg.write_value(lon, -3)
    tg.run()
    assert list(tg.read_value(d).values) == [f32(48.1), -3.0, 520.0]


def test_concat() -> None:
    a = cp.fixed64([[1, 2], [3, 4]]) + cp.value(0.0)
    b = cp.fixed64([['0.1'], [6]])
    c = cp.tensor([[cp.value(7), cp.value(8)]])
    r0, r1, r2, r3 = evaluate(cp.concat([a, c]), cp.concat([a, b, a], axis=1), cp.concat([a, b], axis=-1),
                              cp.concat([cp.fixed64([1, 2]), cp.vector([3]), [4.5]]))
    x = raw_from_number('0.1') / SCALE
    assert r0.tolist() == [[1, 2], [3, 4], [7, 8]]
    assert r1.tolist() == [[1, 2, x, 1, 2], [3, 4, 6, 3, 4]]
    assert r2.tolist() == [[1, 2, x], [3, 4, 6]]
    assert r3.tolist() == [1, 2, 3, 4.5]
    assert cp.concat([b, b]).shape == (4, 1)
    for items, axis in (([a, b], 0), ([a, cp.fixed64([1, 2])], 0), ([a, a], 2), ([cp.fixed64(1), cp.fixed64(2)], 0)):
        with pytest.raises(ValueError):
            cp.concat(items, axis=axis)


def test_combined_state() -> None:
    """Combined numbers as initial value and as state of a task"""
    height, v = cp.fixed64(100), cp.value(0.5)
    p = cp.feedback(lambda s: cp.fixed64([s[1], s[0] + v]), init=cp.fixed64([height, '0.1']))
    tg = cp.LocalTarget(tick=1e-3)
    tg.deploy(cp.Task(p, period=1e-3))
    r = [100 * SCALE, raw_from_number('0.1')]
    for n in range(1, 4):
        tg.step(n * 1e-3)
        r = [r[1], r[0] + SCALE // 2]
        assert tg.read_value(p).raw == r, n


def test_scalar_is_no_sequence() -> None:
    with pytest.raises(TypeError):
        list(cp.fixed64(1))  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        cp.fixed64(1)[0]  # noqa: B018


def test_feedback_accumulates_exactly() -> None:
    v = cp.value(3e-3)
    p0 = cp.fixed64(100000.0)
    p = cp.feedback(lambda prev: prev + v, init=p0)
    tg = cp.LocalTarget(tick=1e-3)
    tg.deploy(cp.Task(p, period=1e-3))
    tg.step(0.1)
    res = tg.read_value(p)
    assert res.raw == p0.raw + 100 * ref_from_float(f32(3e-3))
    # float32 does not move at 100 km with these increments
    assert f32(f32(100000.0) + f32(3e-3)) == f32(100000.0)


def test_integrate_delay_rate() -> None:
    v = cp.vector([cp.value(0.001), cp.value(-2.0), cp.value(250.0)])
    p0 = cp.fixed64([6378137.0, 0.0, -1.0])
    pos = cp.integrate(v, init=p0, method='forward')
    prev = cp.delay(pos, init=p0)
    prev2 = cp.delay(pos, init=[1.0, 2.0, 3.0], n=2)
    vel = cp.rate(pos)
    assert isinstance(pos, cp.fixed64) and isinstance(prev, cp.fixed64)
    tg = cp.LocalTarget(tick=1e-3)
    tg.deploy(cp.Task([pos, prev, prev2, vel], period=1e-3))
    tg.step(1e-3)
    assert tg.read_value(pos).raw == p0.raw
    assert tg.read_value(prev).raw == p0.raw
    assert tg.read_value(prev2).tolist() == [1.0, 2.0, 3.0]
    tg.step(0.01)
    inc = [ref_from_float(f32(f32(x) * f32(1e-3))) for x in (0.001, -2.0, 250.0)]
    assert tg.read_value(pos).raw == [r + 9 * i for r, i in zip(p0.raw, inc)]
    assert tg.read_value(prev).raw == [r + 8 * i for r, i in zip(p0.raw, inc)]
    assert tg.read_value(prev2).raw == [r + 7 * i for r, i in zip(p0.raw, inc)]
    assert isinstance(vel, cp.tensor)
    assert list(tg.read_value(vel).values) == pytest.approx([0.001, -2.0, 250.0], rel=1e-4)  # pyright: ignore[reportUnknownMemberType]


def test_integrate_scalar_init() -> None:
    """One initial number for all elements"""
    pos = cp.integrate(cp.vector([cp.value(1.0), cp.value(-2.0)]), init=cp.fixed64('0.1'), method='forward')
    assert isinstance(pos, cp.fixed64) and pos.shape == (2,)
    tg = cp.LocalTarget(tick=1e-3)
    tg.deploy(cp.Task(pos, period=1e-3))
    tg.step(3e-3)
    r = raw_from_number('0.1')
    assert tg.read_value(pos).raw == [r + 2 * ref_from_float(f32(f32(1e-3) * v)) for v in (1.0, -2.0)]


def test_feedback_with_reset() -> None:
    reset = cp.value(0)
    v = cp.value(1.0)
    p = cp.feedback(lambda prev: cp.iif(reset, 5.0, prev + v), init=cp.fixed64(0))
    tg = cp.LocalTarget(tick=1e-3)
    tg.deploy(cp.Task(p, period=1e-3))
    tg.step(3e-3)
    assert float(tg.read_value(p)) == 3.0
    tg.write_value(reset, 1)
    tg.step(4e-3)
    assert float(tg.read_value(p)) == 5.0


def test_write_value() -> None:
    p = cp.fixed64([1.0, 2.0])
    d = p.sub_to_float([0.0, 0.0])
    tg = cp.Target()
    tg.compile(d)
    tg.run()
    assert list(tg.read_value(d).values) == [1.0, 2.0]
    tg.write_value(p, [6378137.25, '-0.5'])
    tg.run()
    assert list(tg.read_value(d).values) == [f32(6378137.25), -0.5]
    tg.write_value(p, 3)  # One number for all elements
    tg.run()
    assert list(tg.read_value(d).values) == [3.0, 3.0]
    assert tg.read_value(p).tolist() == [3.0, 3.0]


def test_type_errors() -> None:
    p = cp.fixed64([1.0, 2.0])
    with pytest.raises(TypeError):
        p + '1'  # noqa: B018
    with pytest.raises(TypeError):
        p - True  # noqa: B018
    with pytest.raises(TypeError):
        p + (cp.value(1) > 0)  # noqa: B018
    with pytest.raises(TypeError):
        p * 2  # type: ignore[operator]  # noqa: B018
    with pytest.raises(TypeError):
        bool(cp.fixed64(1))
    with pytest.raises(TypeError):
        cp.feedback(lambda s: s, init=cp.fixed64(cp.value(1.0)))
    with pytest.raises(TypeError):
        cp.fixed64(cp.value(1.0)).tolist()
    with pytest.raises(ValueError):
        cp.fixed64([])


def test_grad_of_float_operands() -> None:
    """Floats converted and added to a fixed64, each operation with its derivative"""
    x = cp.value(1.5)
    y = cp.fixed64(4000000) + x
    cases: list[tuple[Any, float]] = [
        (y.sub_to_float(3999999), 1.0),
        ((y - 3999999).to_float(), 1.0),
        ((y + y).to_float(), 2.0),
        ((y - y).to_float(), 0.0),
        ((y - x * 3.0).to_float(), -2.0),
        ((5.0 - y).to_float(), -1.0),
        ((-y).to_float(), -1.0),
        (cp.fixed64(1.0).sub_to_float(y), -1.0),
        (cp.fixed64([x * 2.0, 7, x])[2].to_float(), 1.0),
        (y.sub_to_float(4000000) ** 3, 3 * 1.5 ** 2),
    ]
    grads = [cp.grad(d.item(), x) for d, _ in cases]
    second = cp.grad(grads[-1], x)
    results = evaluate(*[g + 0.0 for g in grads], second)
    assert results == pytest.approx([ref for _, ref in cases] + [6 * 1.5])


def test_grad_of_fixed64() -> None:
    """The gradient of a fixed64 is a float tensor of its shape"""
    a = cp.fixed64(['4000000.5', 2.5, -3])
    b = cp.fixed64(['4000000.25', 1, -7])  # a - b = 0.25, 1.5, 4
    s = cp.fixed64(100)
    m = cp.fixed64([[1, 2, 3], [4, 5, 6]])
    d = a.sub_to_float(b)
    loss = (d * d).sum()
    # The scalar s and the rows of a are used for several elements
    weights = cp.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    loss2 = ((m + a - s).to_float() * weights).sum()
    grads = [cp.grad(loss, a), cp.grad(loss, b), cp.grad(loss, s),
             cp.grad(loss2, m), cp.grad(loss2, a), cp.grad(loss2, s)]
    assert [g.shape for g in grads] == [(3,), (3,), (), (2, 3), (3,), ()]
    results = [list(r.values) for r in evaluate(*grads)]
    assert results[0] == [0.5, 3.0, 8.0]
    assert results[1] == [-0.5, -3.0, -8.0]
    assert results[2] == [0.0]
    assert results[3] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert results[4] == [5.0, 7.0, 9.0]
    assert results[5] == [-21.0]


def test_grad_of_selected_numbers() -> None:
    """Gradients pass indices, slices, joined numbers and selections of the words"""
    a = cp.fixed64([1, 5, -3])
    b = cp.fixed64([2, 4, -6])
    c, i = cp.value(1), cp.value(2)
    w = cp.vector([1.0, 2.0, 3.0])
    cases: list[tuple[Any, list[float], list[float]]] = [
        ((a[1] + b[-1]).to_float().item(), [0, 1, 0], [0, 0, 1]),
        (a[1:].sub_to_float(b[:2]).sum(), [0, 1, 1], [-1, -1, 0]),
        ((a[i].to_float() * 2.0).item(), [0, 0, 2], [0, 0, 0]),
        ((cp.iif(c > 0, a, b).to_float() * w).sum(), [1, 2, 3], [0, 0, 0]),
        ((cp.iif(c < 0, a, b).to_float() * w).sum(), [0, 0, 0], [1, 2, 3]),
        ((cp.minimum(a, b).to_float() * w).sum(), [1, 0, 0], [0, 2, 3]),
        ((cp.maximum(a, b).to_float() * w).sum(), [0, 2, 3], [1, 0, 0]),
        ((cp.clamp(a, -2, 4).to_float() * w).sum(), [1, 0, 0], [0, 0, 0]),
        ((cp.concat([b, a])[2:4].to_float() * cp.vector([5.0, 7.0])).sum(), [7, 0, 0], [0, 0, 5]),
    ]
    results = evaluate(*[cp.grad(x, y) for x, _, _ in cases for y in (a, b)])
    assert [list(r.values) for r in results] == [ref for _, ref_a, ref_b in cases for ref in (ref_a, ref_b)]


def test_grad_of_scaled_ints() -> None:
    n = cp.value(123456789)
    x = cp.value(0.25)
    grads = [cp.grad(cp.fixed64.from_scaled_int(n, 100).to_float().item(), n),
             cp.grad((cp.fixed64(3) + n).to_float().item(), n),
             cp.grad(cp.to_float((cp.fixed64(3) + x).to_scaled_int(100).item()), x),
             cp.grad(cp.to_float((cp.fixed64(3) + x).to_scaled_int(10**6).item()), x)]
    assert evaluate(*grads) == pytest.approx([0.01, 1.0, 100.0, 1e6])


def test_jacobian_of_fixed64() -> None:
    a = cp.fixed64([[1, 2], [3, 4]])
    d = (a[0] - a[1] - a[1]).to_float()
    jac = cp.jacobian(d, a)
    assert jac.shape == (2, 2, 2)
    res, = evaluate(jac)
    assert list(res.values) == [1, 0, -2, 0, 0, 1, 0, -2]
