"""Scalar math functions: compiled results and direct Python evaluation."""
import math
import struct
from typing import Any, Callable

import pytest

import copapy as cp
from copapy import value
from runner_helpers import trig_tol


def evaluate(*exprs: Any) -> list[Any]:
    """Compile and run the expressions, return their results."""
    tg = cp.Target()
    tg.compile(*exprs)
    tg.run()
    return [tg.read_value(e) for e in exprs]


def sign_ref(x: float) -> int:
    return (x > 0) - (x < 0)


TRIG_VALS = [0.0, 0.0001, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.28318530718, 100.0, 1000.0, 100000.0,
             -0.0001, -0.1, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0, -3.5, -4.0, -4.5, -5.0, -5.5, -6.0, -6.28318530718, -100.0, -1000.0, -100000.0]

ARC_VALS = [-1.0, -0.95, -0.9, -0.7, -0.5, -0.1, -0.01, 0.0, 0.01, 0.1, 0.5, 0.7, 0.9, 0.95, 1.0]

UNARY_CASES: list[tuple[Callable[..., Any], Callable[..., Any], list[float]]] = [
    (cp.sqrt, math.sqrt, [0.0, 0.0001, 0.1, 0.5, 1.0, 2.0, 2.5, 6.25, 100.0, 1000.0, 100000.0]),
    (cp.exp, math.exp, [-10.0, -2.5, -1.0, -0.1, 0.0, 0.1, 0.5, 1.0, 2.5, 10.0]),
    (cp.log, math.log, [0.0001, 0.1, 0.5, 0.9, 0.999, 1.0, 2.5, math.e, 1000.0, 100000.0]),
    (cp.sin, math.sin, TRIG_VALS),
    (cp.cos, math.cos, TRIG_VALS),
    (cp.tan, math.tan, TRIG_VALS),
    (cp.tanh, math.tanh, [-20.0, -2.5, -1.0, -0.26, -0.25, -0.24, -0.1, -0.0001, 0.0, 0.0001, 0.1, 0.24, 0.25, 0.26, 1.0, 2.5, 20.0]),
    (cp.asin, math.asin, ARC_VALS),
    (cp.acos, math.acos, ARC_VALS),
    (cp.atan, math.atan, ARC_VALS + [-1000.0, -10.0, -2.0, 2.0, 10.0, 1000.0]),
    (cp.degrees, math.degrees, TRIG_VALS + [math.pi, -math.pi / 2]),
    (cp.radians, math.radians, TRIG_VALS + [180.0, -90.0, 360.0]),
    (cp.abs, abs, [-1000.5, -2.5, -0.0, 0.0, 2.5, 1000.5]),
    (cp.sign, sign_ref, [-1000.5, -2.5, 0.0, 2.5, 1000.5]),
    (cp.nn.relu, lambda x: max(x, 0.0), [-1000.5, -2.5, 0.0, 2.5, 1000.5]),
    (cp.nn.sigmoid, lambda x: 1.0 / (1.0 + math.exp(-x)), [-20.0, -2.5, -1.0, 0.0, 1.0, 2.5, 20.0]),
]


@pytest.mark.parametrize(("cp_func", "ref_func", "args"), UNARY_CASES, ids=[c[0].__name__ for c in UNARY_CASES])
def test_unary_function(cp_func: Callable[..., Any], ref_func: Callable[..., Any], args: list[float]):
    refs = [ref_func(a) for a in args]

    # Called with Python numbers the function is evaluated directly
    for a, ref in zip(args, refs):
        res = cp_func(a)
        assert not isinstance(res, value)
        assert res == pytest.approx(ref, rel=1e-9, abs=1e-12), f"{cp_func.__name__}({a})"  # pyright: ignore[reportUnknownMemberType]

    # Called with a cp.value the function is compiled (float32 precision)
    ret = [cp_func(value(a)) for a in args]
    for a, res, ref in zip(args, evaluate(*ret), refs):
        assert res == pytest.approx(ref, rel=1e-5, abs=trig_tol()), f"compiled {cp_func.__name__}({a})"  # pyright: ignore[reportUnknownMemberType]


BINARY_CASES: list[tuple[Callable[..., Any], Callable[..., Any], list[tuple[float, float]]]] = [
    (cp.atan2, math.atan2, [(1.0, 3.0), (1.0, -3.0), (-1.0, -3.0), (-1.0, 3.0), (1.0, 0.0), (-1.0, 0.0),
                            (0.0, 3.0), (0.0, -3.0), (0.95, 0.01), (-100.0, 0.5)]),
    (cp.pow, math.pow, [(2.0, 3.0), (2.5, 2.0), (2.5, 0.5), (9.0, -1.0), (2.5, 2.111), (0.5, -2.0), (10.0, 0.0), (0.0, 2.0)]),
    (cp.minimum, min, [(1.0, 2.0), (2.0, 1.0), (-1.5, -1.5), (-3.0, 5.0), (0.0, -0.5)]),
    (cp.remainder, math.remainder, [(5.0, 3.0), (-5.0, 3.0), (5.0, -3.0), (1.0, 3.0), (0.0, 3.0), (7.5, 2.0), (3.0, 2.0), (5.0, 2.0)]),
    (cp.maximum, max, [(1.0, 2.0), (2.0, 1.0), (-1.5, -1.5), (-3.0, 5.0), (0.0, -0.5)]),
]


@pytest.mark.parametrize(("cp_func", "ref_func", "args"), BINARY_CASES, ids=[c[0].__name__ for c in BINARY_CASES])
def test_binary_function(cp_func: Callable[..., Any], ref_func: Callable[..., Any], args: list[tuple[float, float]]):
    refs = [ref_func(a, b) for a, b in args]

    for (a, b), ref in zip(args, refs):
        res = cp_func(a, b)
        assert not isinstance(res, value)
        assert res == pytest.approx(ref, rel=1e-9, abs=1e-12), f"{cp_func.__name__}({a}, {b})"  # pyright: ignore[reportUnknownMemberType]

    # Both arguments variable, only the first or only the second one
    ret = [r for a, b in args for r in (cp_func(value(a), value(b)), cp_func(value(a), b), cp_func(a, value(b)))]
    results = evaluate(*ret)
    for i, res in enumerate(results):
        a, b = args[i // 3]
        assert res == pytest.approx(refs[i // 3], rel=1e-5, abs=1e-5), f"compiled {cp_func.__name__}({a}, {b}), variant {i % 3}"  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize(("x", "lo", "hi"), [(-2.5, 0.0, 1.0), (0.3, 0.0, 1.0), (2.5, 0.0, 1.0), (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (-7.0, -5.0, -1.0)])
def test_clamp(x: float, lo: float, hi: float):
    ref = min(max(x, lo), hi)
    assert cp.clamp(x, lo, hi) == pytest.approx(ref)  # pyright: ignore[reportUnknownMemberType]

    res, = evaluate(cp.clamp(value(x), lo, hi))
    assert res == pytest.approx(ref, rel=1e-6)  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize('name', ['degrees', 'radians'])
def test_angle_conversion_types(name: str):
    """Element-wise result of the type and shape of the input, as float also for ints"""
    convert: Any = getattr(cp, name)
    ref_func: Callable[[float], float] = getattr(math, name)
    nums = [0.5, -math.pi, 3.0]
    ref = [ref_func(x) for x in nums]
    vals = [value(x) for x in nums]
    assert list(convert(cp.vector(nums)).values) == pytest.approx(ref)  # pyright: ignore[reportUnknownMemberType]
    vec, packed, mat, arr = convert(cp.vector(vals)), convert(cp.vector(vals, packed=True)), \
        convert(cp.tensor([vals, vals])), convert(cp.array(nums))
    int_val, int_arr = convert(value(2)), convert(cp.array([1, 2]))
    assert isinstance(vec, cp.vector) and isinstance(packed, cp.vector)
    assert isinstance(mat, cp.tensor) and mat.shape == (2, 3)
    assert isinstance(arr, cp.array) and int_val.dtype == int_arr.dtype == 'float'
    grad = cp.grad(convert(vals[0]), vals[0])
    r_vec, r_packed, r_mat, r_arr, r_int, r_int_arr, r_grad = evaluate(vec, packed, mat, arr, int_val, int_arr, grad)
    assert list(r_vec) == pytest.approx(ref, rel=1e-6)  # pyright: ignore[reportUnknownMemberType]
    assert list(r_packed) == pytest.approx(ref, rel=1e-6)  # pyright: ignore[reportUnknownMemberType]
    assert list(r_mat.values) == pytest.approx(ref * 2, rel=1e-6)  # pyright: ignore[reportUnknownMemberType]
    assert list(r_arr) == pytest.approx(ref, rel=1e-6)  # pyright: ignore[reportUnknownMemberType]
    assert r_int == pytest.approx(ref_func(2), rel=1e-6)  # pyright: ignore[reportUnknownMemberType]
    assert list(r_int_arr) == pytest.approx([ref_func(1), ref_func(2)], rel=1e-6)  # pyright: ignore[reportUnknownMemberType]
    assert r_grad == pytest.approx(ref_func(1), rel=1e-6)  # pyright: ignore[reportUnknownMemberType]


def test_remainder_values():
    """Exact results for exact quotients (ties to even) and small integers"""
    vals = [(5.0, 3.0), (-5.0, 3.0), (5.0, -3.0), (1.0, 3.0), (0.0, 3.0), (6.0, 3.0), (7.5, 2.0), (-7.5, 2.0),
            (1.0, 2.0), (3.0, 2.0), (5.0, 2.0), (-1.0, 2.0), (-3.0, 2.0), (-5.0, 2.0),  # Ties
            (1e6, 0.375), (2.0 ** 22 - 1, 1.0), (2.0 ** 22 - 0.5, 1.0), (1.0 - 2.0 ** 22, 1.0), (1e-30, 2.0), (3e30, 2.5e30)]
    ref = [math.remainder(x, y) for x, y in vals]
    assert [cp.remainder(x, y) for x, y in vals] == ref
    scalars = [r for x, y in vals for r in (cp.remainder(value(x), value(y)), cp.remainder(value(x), y))]
    *res, arr = evaluate(*scalars, cp.remainder(cp.array([x for x, _ in vals]), cp.array([y for _, y in vals])))
    assert res[::2] == res[1::2] == list(arr) == pytest.approx(ref, rel=1e-6, abs=0)  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize('y', [2 * math.pi, 360.0, -0.7])
def test_remainder_accuracy(y: float):
    """The error is not larger than the resolution of x as float32"""
    def f32(v: float) -> float:
        return float(struct.unpack('f', struct.pack('f', v))[0])

    quotients = [q + d for q in (0, 1, -1, 7, -12, 150, -3001, 70000) for d in (-0.49, -0.2, 0.0, 0.1, 0.45)]
    xs = [f32(q * y) for q in quotients]
    res_const, res_var = evaluate(cp.remainder(cp.array(xs), y), cp.remainder(cp.array(xs), value(y)))
    for x, *results in zip(xs, res_const, res_var):
        for res in results:
            assert abs(res - math.remainder(x, f32(y))) <= abs(x) * 2.0 ** -23, f"remainder({x}, {y})"


def test_remainder_types():
    """Element-wise float result of the type and shape of the input, also for ints"""
    nums, divs = [5, -7, 9, 2], [3, 2, -4, 7]
    ref = [math.remainder(x, y) for x, y in zip(nums, divs)]
    ref_s = [math.remainder(x, 2.5) for x in nums]
    ref_r = [math.remainder(7.5, y) for y in divs]

    const = cp.remainder(cp.vector(nums), 2.5)
    assert isinstance(const, cp.vector) and list(const.values) == ref_s

    def vec(data: list[int]) -> Any:
        return cp.vector(value(x) for x in data)

    def packed(data: list[int]) -> Any:
        return cp.vector([value(x) for x in data], packed=True)

    def mat(data: list[int]) -> Any:
        return cp.tensor([value(x) for x in data], (2, 2))

    for make in (vec, packed, mat, cp.array):
        x, y = make(nums), make(divs)
        results = [cp.remainder(x, y), cp.remainder(x, 2.5), cp.remainder(x, value(2.5)), cp.remainder(7.5, y)]
        for r in results:
            assert type(r) is type(x) and r.shape == x.shape and r.dtype == 'float'
        flat = [list(r.values) if isinstance(r, cp.vector | cp.tensor) else list(r) for r in evaluate(*results)]
        assert flat == [ref, ref_s, ref_s, ref_r]

    assert cp.remainder(value(7), 2).dtype == 'float'
    assert evaluate(cp.remainder(value(7), 2), cp.remainder(7, value(4))) == [-1.0, -1.0]


def test_remainder_mixed_elements():
    """Numbers as elements (computed in double precision) next to values"""
    xs, ys = [5.0, 7.5, 9.0, 3.0], [3.0, 2.0, 3.5, 2.0]
    ref = [math.remainder(x, y) for x, y in zip(xs, ys)]
    const, mixed = cp.vector(xs), [value(ys[0]), ys[1], value(ys[2]), ys[3]]
    results = [cp.remainder(const, cp.vector(mixed)), cp.remainder(const, cp.vector(mixed, packed=True)),
               cp.remainder(const, cp.tensor(mixed, packed=True)), cp.remainder(cp.tensor(xs), cp.vector(mixed))]
    assert [type(r) for r in results] == [cp.vector, cp.vector, cp.tensor, cp.tensor]
    assert [list(r.values) for r in evaluate(*results)] == [ref] * 4

    large = [i * 0.75 - 30.0 for i in range(100)]  # Packed by its size
    res = cp.remainder(cp.vector(large), value(4.0))
    assert res._array is not None
    assert list(evaluate(res)[0]) == [math.remainder(x, 4.0) for x in large]


def test_remainder_special_values():
    """y = 0 gives x on the target, an exception for Python numbers"""
    zero = [(1.5, 0.0), (-2.0, -0.0), (0.0, 0.0), (7, 0)]
    exprs = [r for x, y in zero for r in (cp.remainder(value(x), value(y)), cp.remainder(value(x), y))]
    assert evaluate(*exprs) == [x for x, _ in zero for _ in range(2)]
    assert list(evaluate(cp.remainder(cp.array([1.5, -2.0, 0.0]), value(0.0)))[0]) == [1.5, -2.0, 0.0]
    for x, y in [(math.inf, 2.0), (math.nan, 2.0), (1.0, math.nan)]:
        assert not math.isfinite(evaluate(cp.remainder(value(x), value(y)))[0])
    for x, y in [(1.0, 0.0), (math.inf, 2.0)]:
        with pytest.raises(ValueError):
            cp.remainder(x, y)
    for unsupported in (cp.cxvalue(value(1.0), 2.0), cp.fixed64(1.0), 1j):
        with pytest.raises(TypeError):
            cp.remainder(unsupported, value(2.0))  # type: ignore


def test_remainder_wraps_angles():
    """Shortest way between two angles, across the discontinuity at pi"""
    target, angle = value(3.0), value(-3.0)
    error = cp.remainder(target - angle, 2 * math.pi)
    assert evaluate(error) == pytest.approx([6.0 - 2 * math.pi], abs=1e-6)  # pyright: ignore[reportUnknownMemberType]


def test_power_operator():
    a_i = 9
    a_f = 2.5
    c_i = value(a_i)
    c_f = value(a_f)

    ret_test = (c_f ** 2, c_i ** 2, c_i ** -1, c_i ** 0.5, c_i ** 2.111, c_f ** 2.111, c_f ** -2, 2 ** c_f)
    # int ** int is an int: 9 ** -1 is 1 / 9 truncated towards zero
    ret_refe = (a_f ** 2, a_i ** 2, 0, a_i ** 0.5, a_i ** 2.111, a_f ** 2.111, a_f ** -2, 2 ** a_f)

    for test, ref in zip(ret_test, ret_refe):
        assert isinstance(test, value)
        assert test.dtype == type(ref).__name__

    for test, res, ref in zip(ret_test, evaluate(*ret_test), ret_refe):
        assert res == pytest.approx(ref, rel=1e-5), f"{test}: {res} != {ref}"  # pyright: ignore[reportUnknownMemberType]


def test_result_dtypes():
    """Integer arguments keep the integer type where Python's math does"""
    c_i = value(-9)

    cases = [
        (cp.abs(c_i), int, 9),
        (cp.sign(c_i), int, -1),
        (cp.sign(value(0)), int, 0),
        (cp.minimum(c_i, 5), int, -9),
        (cp.maximum(c_i, 5), int, 5),
        (cp.sqrt(-c_i), float, 3.0),
        (cp.exp(value(0)), float, 1.0),
        (cp.sin(value(0)), float, 0.0),
    ]

    for test, typ, _ in cases:
        assert isinstance(test, value)
        assert test.dtype == typ.__name__

    for (test, typ, ref), res in zip(cases, evaluate(*(c[0] for c in cases))):
        assert isinstance(res, typ), f"{test}: result {res!r} is not of type {typ.__name__}"
        assert res == pytest.approx(ref)  # pyright: ignore[reportUnknownMemberType]


def test_identities():
    """Combinations of functions that must cancel out"""
    x = 0.7
    c = value(x)

    ret_test = (cp.sin(c) ** 2 + cp.cos(c) ** 2,
                cp.tan(c) - cp.sin(c) / cp.cos(c),
                cp.exp(cp.log(c)),
                cp.log(cp.exp(c)),
                cp.asin(cp.sin(c)),
                cp.acos(cp.cos(c)),
                cp.atan(cp.tan(c)),
                cp.atan2(cp.sin(c), cp.cos(c)),
                cp.sqrt(c) ** 2,
                cp.abs(c) * cp.sign(c))
    ret_refe = (1.0, 0.0, x, x, x, x, x, x, x, x)

    for res, ref in zip(evaluate(*ret_test), ret_refe):
        assert res == pytest.approx(ref, abs=1e-5)  # pyright: ignore[reportUnknownMemberType]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
