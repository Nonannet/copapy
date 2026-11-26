"""
Discrete Fourier transforms with the interface of numpy.fft.

The transforms are computed by a single array stencil: the iterative radix-2
FFT for lengths that are a power of 2, the direct sum (n^2 operations) for
other lengths. The execution time only depends on the length, not on the
values. The twiddle factors are computed at trace time in double precision
and stored as constant table. Constant inputs are transformed at trace time.

Automatic differentiation is supported. A spectral analysis of 256 samples
taken with a sampling frequency of 1 kHz:

    >>> window = cp.windows.hann(256, sym=False)
    >>> magnitude = abs(cp.fft.rfft(samples * window))
    >>> freqs = cp.fft.rfftfreq(256, d=1e-3)
"""
import cmath
import math
from typing import Any, Sequence

from ._basic_types import ArrayNet, value
from ._arrays import array, _add_array_op, _size
from ._tensors import tensor
from ._complex import cxtensor

__all__ = ["fft", "ifft", "rfft", "irfft", "fftfreq", "rfftfreq"]

# Flags of the fft stencil (see aux_arr_fft_float)
_IMAG = 1  # The imaginary part of the input is read
_HERMITIAN = 2  # The elements above n / 2 are the conjugates of the elements below
_FOLD = 4  # X_k + conj(X_(n-k)) is written: the adjoint of the hermitian input
_PACKED = 8  # The imaginary part is stored after the real part in the first argument


def _is_pow2(n: int) -> bool:
    return n & (n - 1) == 0


def _twiddle_table(n: int, inverse: bool, scale: float) -> list[float]:
    """Table of the fft stencil: the real parts and the imaginary parts of the
    twiddle factors, then the scale. For n a power of 2 the factors
    exp(-+2 pi i k / len) for k < len / 2 of each stage len = 2, 4, ..., n are
    stored contiguously (n - 1 factors), otherwise exp(-+2 pi i l / n) for l < n."""
    sign = 1.0 if inverse else -1.0
    if _is_pow2(n):
        angles = [2.0 * math.pi * k / (2 * h) for h in (1 << e for e in range(n.bit_length() - 1)) for k in range(h)]
    else:
        angles = [2.0 * math.pi * k / n for k in range(n)]
    return [math.cos(a) for a in angles] + [sign * math.sin(a) for a in angles] + [scale]


def _bit_reversed(n: int) -> list[int]:
    """Indices 0 to n - 1 (n a power of 2) with reversed bit order"""
    bits = n.bit_length() - 1
    return [int(format(j, f'0{bits}b')[::-1], 2) if bits else 0 for j in range(n)]


def _fft_op(re: array[Any], im: array[Any] | None, n: int, m: int, batch: int, flags: int, table: Sequence[float]) -> array[float]:
    """Transform by the fft stencil of batch rows with m input elements (zero
    padded to n). The result has the shape (2, batch, n): the real and the
    imaginary parts. With the packed flag re holds both parts and im is None."""
    if im is None:
        im = array([0.0], 'float')  # Not read
    params = array([n, m, flags, batch] + (_bit_reversed(n) if _is_pow2(n) else []), 'int')
    node = _add_array_op('fft_floatarr_floatarr', [re.net, im.net, array(list(table), 'float').net, params.net], 2 * batch * n)
    assert isinstance(node.result, ArrayNet)
    return array._from_net(node.result, (2, batch, n))


def _scale(n: int, norm: str | None, inverse: bool) -> float:
    if norm is None or norm == 'backward':
        return 1.0 / n if inverse else 1.0
    if norm == 'ortho':
        return 1.0 / math.sqrt(n)
    if norm == 'forward':
        return 1.0 if inverse else 1.0 / n
    raise ValueError(f"norm must be 'backward', 'ortho' or 'forward', not {norm!r}")


def _transform_numbers(x: list[complex], n: int, inverse: bool) -> list[complex]:
    """Discrete Fourier transform of n numbers (unscaled) in double precision"""
    sign = 1.0 if inverse else -1.0
    if n == 1:
        return list(x)
    if _is_pow2(n):
        even = _transform_numbers(x[0::2], n // 2, inverse)
        odd = _transform_numbers(x[1::2], n // 2, inverse)
        tw = [cmath.exp(sign * 2j * math.pi * k / n) * odd[k] for k in range(n // 2)]
        return [even[k] + tw[k] for k in range(n // 2)] + [even[k] - tw[k] for k in range(n // 2)]
    w = [cmath.exp(sign * 2j * math.pi * k / n) for k in range(n)]
    return [sum(x[j] * w[j * k % n] for j in range(n)) for k in range(n)]


class _Input:
    """Input of a transform: the parts as tensors with the transformed axis last"""

    def __init__(self, a: Any, axis: int, real: bool = False):
        c = a if isinstance(a, cxtensor) else cxtensor(a)
        if c.ndim == 0:
            raise ValueError("The transform requires at least one dimension")
        if real and c._im is not None:
            raise TypeError("The input of rfft must be real")
        if not -c.ndim <= axis < c.ndim:
            raise ValueError(f"axis {axis} is out of bounds for {c.ndim} dimensions")
        self.axis = axis % c.ndim
        self.perm = [i for i in range(c.ndim) if i != self.axis] + [self.axis]
        if self.axis != c.ndim - 1:
            c = c.transpose(*self.perm)
        self.c = c
        self.length = c.shape[-1]
        self.batch_shape = c.shape[:-1]
        self.batch = _size(self.batch_shape)

    def truncated(self, size: int) -> cxtensor:
        """Parts with at most size elements in the transformed axis"""
        if self.length <= size:
            return self.c
        return self.c[(slice(None),) * (self.c.ndim - 1) + (slice(0, size),)]

    def restore(self, t: Any) -> Any:
        """Result with the transformed axis moved back to its position"""
        if self.axis == len(self.perm) - 1:
            return t
        return t.transpose(*[self.perm.index(i) for i in range(len(self.perm))])


def _transform(inp: _Input, n: int, m_max: int, inverse: bool, scale: float,
               hermitian: bool = False, out_len: int | None = None, real_out: bool = False) -> Any:
    """Transform of the input rows (m_max elements used) to n elements, the
    first out_len elements of each row are returned"""
    if n < 1:
        raise ValueError(f"Invalid number of data points {n}")
    c = inp.truncated(m_max)
    m = c.shape[-1]
    out_len = n if out_len is None else out_len
    shape = inp.batch_shape + (out_len,)
    re, im = c._re, c._im

    if re._is_constant() and (im is None or im._is_constant()):
        re_v = [float(v) for v in re.values if not isinstance(v, value)]
        im_v = [0.0] * len(re_v) if im is None else [float(v) for v in im.values if not isinstance(v, value)]
        out_re: list[float] = []
        out_im: list[float] = []
        for b in range(inp.batch):
            x = [complex(re_v[b * m + j], im_v[b * m + j]) for j in range(m)] + [0j] * (n - m)
            if hermitian:
                x = [x[j] if j <= n // 2 else x[n - j].conjugate() for j in range(n)]
            y = _transform_numbers(x, n, inverse)
            out_re += [v.real * scale for v in y[:out_len]]
            out_im += [v.imag * scale for v in y[:out_len]]
        if real_out:
            return inp.restore(tensor(out_re, shape))
        return inp.restore(cxtensor(tensor(out_re, shape), tensor(out_im, shape)))

    flags = (_IMAG if im is not None else 0) | (_HERMITIAN if hermitian else 0)
    re_arr = re._force_array().reshape(inp.batch, m)
    im_arr = None if im is None else im._force_array().reshape(inp.batch, m)
    out = _fft_op(re_arr, im_arr, n, m, inp.batch, flags, _twiddle_table(n, inverse, scale))
    def part(i: int) -> tensor[float]:
        sub = out[i, :, :out_len]  # Strided copy of the first out_len elements of the rows
        assert isinstance(sub, array)
        return tensor._from_array(sub.reshape(*shape))

    part_re = part(0)
    if real_out:
        return inp.restore(part_re)
    part_im = part(1)
    return inp.restore(cxtensor(part_re, part_im))


def fft(a: Any, n: int | None = None, axis: int = -1, norm: str | None = None) -> cxtensor:
    """
    Discrete Fourier transform X_k = sum_j x_j exp(-2 pi i j k / n) along one axis
    (like numpy.fft.fft).

    Arguments:
        a: cxtensor, tensor, vector or a nested sequence of numbers, complex
            numbers, copapy values or cxvalues
        n: Length of the transform, the input is zero padded or truncated
            to n elements. By default the length of the axis.
        axis: Axis to transform
        norm: 'backward' (default, no scaling), 'ortho' (1 / sqrt(n)) or
            'forward' (1 / n)

    Returns:
        Complex spectrum, the frequencies of the elements are given by fftfreq
    """
    inp = _Input(a, axis)
    n = inp.length if n is None else n
    return _transform(inp, n, n, False, _scale(n, norm, False))  # type: ignore[no-any-return]


def ifft(a: Any, n: int | None = None, axis: int = -1, norm: str | None = None) -> cxtensor:
    """
    Inverse discrete Fourier transform x_j = 1 / n * sum_k X_k exp(2 pi i j k / n)
    along one axis (like numpy.fft.ifft).

    Arguments:
        a: Complex spectrum: cxtensor, tensor, vector or a nested sequence
        n: Length of the transform, the input is zero padded or truncated
            to n elements. By default the length of the axis.
        axis: Axis to transform
        norm: 'backward' (default, 1 / n), 'ortho' (1 / sqrt(n)) or 'forward'
            (no scaling)

    Returns:
        Complex signal
    """
    inp = _Input(a, axis)
    n = inp.length if n is None else n
    return _transform(inp, n, n, True, _scale(n, norm, True))  # type: ignore[no-any-return]


def rfft(a: Any, n: int | None = None, axis: int = -1, norm: str | None = None) -> cxtensor:
    """
    Discrete Fourier transform of a real input (like numpy.fft.rfft): the
    n // 2 + 1 elements of the spectrum for the frequencies 0 to n / 2, the
    other elements are the complex conjugates of these.

    Arguments:
        a: Real input: tensor, vector or a nested sequence of numbers or
            copapy values
        n: Length of the transform, the input is zero padded or truncated
            to n elements. By default the length of the axis.
        axis: Axis to transform
        norm: 'backward' (default, no scaling), 'ortho' (1 / sqrt(n)) or
            'forward' (1 / n)

    Returns:
        Complex spectrum with n // 2 + 1 elements in the transformed axis, the
        frequencies are given by rfftfreq
    """
    inp = _Input(a, axis, real=True)
    n = inp.length if n is None else n
    return _transform(inp, n, n, False, _scale(n, norm, False), out_len=n // 2 + 1)  # type: ignore[no-any-return]


def irfft(a: Any, n: int | None = None, axis: int = -1, norm: str | None = None) -> tensor[float]:
    """
    Inverse of rfft (like numpy.fft.irfft): the real signal of a spectrum
    given for the frequencies 0 to n / 2. The imaginary parts of the elements
    for the frequency 0 and n / 2 (even n) do not contribute.

    Arguments:
        a: Complex spectrum: cxtensor, tensor, vector or a nested sequence
        n: Length of the output, by default 2 * (m - 1) for m input elements
            in the transformed axis. The input is zero padded or truncated
            to n // 2 + 1 elements.
        axis: Axis to transform
        norm: 'backward' (default, 1 / n), 'ortho' (1 / sqrt(n)) or 'forward'
            (no scaling)

    Returns:
        Real signal with n elements in the transformed axis
    """
    inp = _Input(a, axis)
    n = 2 * (inp.length - 1) if n is None else n
    return _transform(inp, n, n // 2 + 1, True, _scale(max(n, 1), norm, True), hermitian=True, real_out=True)  # type: ignore[no-any-return]


def fftfreq(n: int, d: float = 1.0) -> list[float]:
    """
    Frequencies of the elements of the result of fft (like numpy.fft.fftfreq):
    0, 1, ..., (n - 1) // 2, -(n // 2), ..., -1 divided by n * d.

    Arguments:
        n: Length of the transform
        d: Sample spacing (inverse of the sampling frequency)

    Returns:
        Frequencies in the unit of 1 / d
    """
    if n < 1:
        raise ValueError(f"Invalid number of data points {n}")
    return [(k if k < (n + 1) // 2 else k - n) / (n * d) for k in range(n)]


def rfftfreq(n: int, d: float = 1.0) -> list[float]:
    """
    Frequencies of the elements of the result of rfft (like numpy.fft.rfftfreq):
    0, 1, ..., n // 2 divided by n * d.

    Arguments:
        n: Length of the transform
        d: Sample spacing (inverse of the sampling frequency)

    Returns:
        Frequencies in the unit of 1 / d
    """
    if n < 1:
        raise ValueError(f"Invalid number of data points {n}")
    return [k / (n * d) for k in range(n // 2 + 1)]
