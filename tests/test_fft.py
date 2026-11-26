"""Tests for cp.fft: the fft array stencil (radix-2 FFT and direct DFT), the
trace-time transform of constant inputs and the automatic differentiation.

The results are compared to a direct DFT in double precision (pure Python),
the gradients to central differences of the same reference."""
import cmath
import math
from typing import Any, Callable

import pytest

import copapy as cp
from copapy.backend import get_dag_stats

SIZES = [1, 2, 3, 4, 5, 6, 8, 12, 16, 64]


# --- Reference (pure Python, double precision) ---

def dft(x: list[complex], inverse: bool = False) -> list[complex]:
    n = len(x)
    s = 1.0 if inverse else -1.0
    return [sum(x[j] * cmath.exp(s * 2j * math.pi * j * k / n) for j in range(n)) for k in range(n)]


def pad(x: list[complex], n: int) -> list[complex]:
    return (x + [0j] * n)[:n]


def ref_irfft(z: list[complex], n: int) -> list[float]:
    h = n // 2 + 1
    z = pad(z, h)
    full = [z[k] if k < h else z[n - k].conjugate() for k in range(n)]
    return [v.real / n for v in dft(full, True)]


def signal(n: int, seed: int = 0) -> list[complex]:
    return [complex(math.sin(1.3 * j + seed + 0.2), math.cos(0.7 * j * (seed + 1))) for j in range(n)]


# --- Helpers ---

def evaluate(*exprs: Any) -> list[Any]:
    tg = cp.Target()
    tg.compile(*exprs)
    tg.run()
    return [tg.read_value(e) for e in exprs]


def complex_values(c: cp.cxtensor) -> list[complex]:
    re, im = evaluate(c.real, c.imag)
    return [complex(a, b) for a, b in zip(re.values, im.values)]


def cx_input(x: list[complex]) -> cp.cxtensor:
    return cp.cxtensor(cp.tensor([cp.value(v.real) for v in x]), cp.tensor([cp.value(v.imag) for v in x]))


def real_input(x: list[float]) -> cp.tensor[float]:
    return cp.tensor([cp.value(v) for v in x])


def assert_close(got: list[Any], ref: list[Any], tol: float = 2e-6) -> None:
    scale = max(1.0, max(abs(v) for v in ref))
    assert len(got) == len(ref)
    for a, b in zip(got, ref):
        assert abs(a - b) <= tol * scale, f"{got} != {ref}"


def numeric_grad(f: Callable[[list[float]], float], x: list[float], eps: float = 1e-6) -> list[float]:
    ret = []
    for i in range(len(x)):
        xp, xm = list(x), list(x)
        xp[i] += eps
        xm[i] -= eps
        ret.append((f(xp) - f(xm)) / (2 * eps))
    return ret


def weights(n: int) -> list[float]:
    return [0.3 + 0.1 * math.cos(1.7 * k) for k in range(n)]


# --- Forward transforms ---

@pytest.mark.parametrize('n', SIZES)
def test_fft_ifft(n: int) -> None:
    x = signal(n)
    assert_close(complex_values(cp.fft.fft(cx_input(x))), dft(x))
    assert_close(complex_values(cp.fft.ifft(cx_input(x))), [v / n for v in dft(x, True)])


@pytest.mark.parametrize('n', SIZES)
def test_rfft_irfft(n: int) -> None:
    x = [v.real for v in signal(n)]
    spec = cp.fft.rfft(real_input(x))
    assert spec.shape == (n // 2 + 1,)
    assert_close(complex_values(spec), dft([complex(v) for v in x])[:n // 2 + 1])
    back, = evaluate(cp.fft.irfft(spec, n))
    assert_close(list(back.values), x)


@pytest.mark.parametrize('m,n', [(5, 8), (8, 5), (3, 7), (7, 3)])
def test_padding_and_truncation(m: int, n: int) -> None:
    x = signal(m)
    assert_close(complex_values(cp.fft.fft(cx_input(x), n)), dft(pad(x, n)))
    xr = [v.real for v in x]
    assert_close(complex_values(cp.fft.rfft(real_input(xr), n)), dft(pad([complex(v) for v in xr], n))[:n // 2 + 1])
    out, = evaluate(cp.fft.irfft(cx_input(x), n))
    assert_close(list(out.values), ref_irfft(x, n))


def test_irfft_default_length() -> None:
    z = signal(5)
    out = cp.fft.irfft(cx_input(z))
    assert out.shape == (8,)
    assert_close(list(evaluate(out)[0].values), ref_irfft(z, 8))


@pytest.mark.parametrize('norm', ['backward', 'ortho', 'forward'])
def test_norm(norm: str) -> None:
    n = 6
    x = signal(n)
    f = {'backward': 1.0, 'ortho': 1.0 / math.sqrt(n), 'forward': 1.0 / n}[norm]
    fi = {'backward': 1.0 / n, 'ortho': 1.0 / math.sqrt(n), 'forward': 1.0}[norm]
    assert_close(complex_values(cp.fft.fft(cx_input(x), norm=norm)), [v * f for v in dft(x)])
    assert_close(complex_values(cp.fft.ifft(cx_input(x), norm=norm)), [v * fi for v in dft(x, True)])
    with pytest.raises(ValueError):
        cp.fft.fft(cx_input(x), norm='other')


@pytest.mark.parametrize('axis', [0, 1, -1])
def test_axis_and_batch(axis: int) -> None:
    rows = [signal(4, seed) for seed in range(3)]  # 3 x 4
    t = cp.cxtensor(cp.tensor([[cp.value(v.real) for v in r] for r in rows]),
                    cp.tensor([[cp.value(v.imag) for v in r] for r in rows]))
    out = cp.fft.fft(t, axis=axis)
    assert out.shape == (3, 4)
    got = complex_values(out)
    if axis == 0:
        cols = [dft([rows[i][j] for i in range(3)]) for j in range(4)]
        ref = [cols[j][i] for i in range(3) for j in range(4)]
    else:
        ref = [v for r in rows for v in dft(r)]
    assert_close(got, ref)


def test_constant_input() -> None:
    """Constant inputs are transformed at trace time in double precision"""
    x = signal(6)
    out = cp.fft.fft(x)
    assert all(isinstance(v, float) for v in out.real.values + out.imag.values)
    assert [complex(a, b) for a, b in zip(out.real.values, out.imag.values)] == pytest.approx(dft(x), abs=1e-12)
    back = cp.fft.irfft(cp.fft.rfft([v.real for v in x]), 6)
    assert list(back.values) == pytest.approx([v.real for v in x], abs=1e-12)


def test_input_types() -> None:
    x = [1.0, 2.0, -1.0, 0.5]
    ref = dft([complex(v) for v in x])
    assert_close(complex_values(cp.fft.fft(cp.vector([cp.value(v) for v in x]))), ref)
    assert_close(complex_values(cp.fft.fft([cp.value(v) for v in x])), ref)
    assert_close(complex_values(cp.fft.fft(cp.array(x) + cp.value(0.0))), ref)
    with pytest.raises(TypeError):
        cp.fft.rfft(cx_input(signal(4)))
    with pytest.raises(ValueError):
        cp.fft.fft(cp.tensor(cp.value(1.0)))


def test_single_stencil() -> None:
    """The transform and the split into real and imaginary part are array stencils"""
    out = cp.fft.fft(cx_input(signal(64)))
    stats = get_dag_stats([out.real.sum().net, out.imag.sum().net])
    assert stats.get('fft_floatarr_floatarr') == 1
    assert 'mul_float_float' not in stats and 'add_float_float' not in stats


def test_fftfreq() -> None:
    assert cp.fft.fftfreq(5, 0.1) == pytest.approx([0.0, 2.0, 4.0, -4.0, -2.0])
    assert cp.fft.fftfreq(4) == pytest.approx([0.0, 0.25, -0.5, -0.25])
    assert cp.fft.rfftfreq(5, 0.1) == pytest.approx([0.0, 2.0, 4.0])
    assert cp.fft.rfftfreq(4) == pytest.approx([0.0, 0.25, 0.5])


# --- Automatic differentiation ---

@pytest.mark.parametrize('n', [1, 4, 5, 8])
@pytest.mark.parametrize('inverse', [False, True])
def test_grad_fft(n: int, inverse: bool) -> None:
    c = weights(n)
    x = signal(n)

    def loss_ref(p: list[float]) -> float:
        y = dft([complex(p[j], p[n + j]) for j in range(n)], inverse)
        return sum(ck * abs(v) ** 2 + 0.5 * v.real for ck, v in zip(c, y))

    re = [cp.value(v.real) for v in x]
    im = [cp.value(v.imag) for v in x]
    y = (cp.fft.ifft if inverse else cp.fft.fft)(cp.cxtensor(cp.tensor(re), cp.tensor(im)), norm='forward' if inverse else 'backward')
    loss = (y.abs2() * c).sum() + y.real.sum() * 0.5
    grads = evaluate(*cp.grad(loss, re + im))
    assert_close(grads, numeric_grad(loss_ref, [v.real for v in x] + [v.imag for v in x]), 1e-5)


@pytest.mark.parametrize('m,n', [(4, 4), (5, 5), (3, 8), (8, 6)])
def test_grad_rfft(m: int, n: int) -> None:
    h = n // 2 + 1
    c = weights(h)
    x = [v.real for v in signal(m)]

    def loss_ref(p: list[float]) -> float:
        y = dft(pad([complex(v) for v in p], n))[:h]
        return sum(ck * abs(v) ** 2 for ck, v in zip(c, y)) / n ** 2  # ortho: |X|^2 / n

    xs = [cp.value(v) for v in x]
    loss = (cp.fft.rfft(cp.tensor(xs), n, norm='ortho').abs2() * c).sum() * (1.0 / n)
    grads = evaluate(*cp.grad(loss, xs))
    assert_close(grads, numeric_grad(loss_ref, x), 1e-5)


@pytest.mark.parametrize('m,n', [(3, 4), (3, 5), (5, 8), (2, 6), (6, 6)])
def test_grad_irfft(m: int, n: int) -> None:
    c = weights(n)
    z = signal(m)

    def loss_ref(p: list[float]) -> float:
        y = ref_irfft([complex(p[k], p[m + k]) for k in range(m)], n)
        return sum(cj * v * v for cj, v in zip(c, y)) + sum(y)

    re = [cp.value(v.real) for v in z]
    im = [cp.value(v.imag) for v in z]
    y = cp.fft.irfft(cp.cxtensor(cp.tensor(re), cp.tensor(im)), n)
    loss = (y * y * c).sum() + y.sum()
    grads = evaluate(*cp.grad(loss, re + im))
    assert_close(grads, numeric_grad(loss_ref, [v.real for v in z] + [v.imag for v in z]), 1e-5)


def test_grad_real_input_axis() -> None:
    """Gradient through a batch of real rows transformed along the first axis"""
    data = [[math.sin(i * 1.1 + j * 0.4) for j in range(3)] for i in range(4)]
    xs = [[cp.value(v) for v in row] for row in data]

    def loss_ref(p: list[float]) -> float:
        cols = [[complex(p[i * 3 + j]) for i in range(4)] for j in range(3)]
        return sum(abs(v) ** 2 * (k + 1) for col in cols for k, v in enumerate(dft(col)[:3]))

    spec = cp.fft.rfft(cp.tensor(xs), axis=0)
    assert spec.shape == (3, 3)
    loss = (spec.abs2() * [[1.0] * 3, [2.0] * 3, [3.0] * 3]).sum()
    flat = [v for row in xs for v in row]
    grads = evaluate(*cp.grad(loss, flat))
    assert_close(grads, numeric_grad(loss_ref, [v for row in data for v in row]), 1e-5)


def test_grad_chained_fft() -> None:
    """Second transform of a spectrum: the gradient passes the packed result"""
    x = [v.real for v in signal(8)]
    xs = [cp.value(v) for v in x]
    loss = (cp.fft.ifft(cp.fft.fft(cp.tensor(xs))).real * weights(8)).sum()
    grads = evaluate(*cp.grad(loss, xs))
    assert_close(grads, weights(8))
