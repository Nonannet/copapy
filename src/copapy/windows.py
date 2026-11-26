"""
Window functions for spectral analysis and filter design, with the interface
of scipy.signal.windows. The windows are computed at trace time in double
precision and returned as list of floats, they generate no code until they
are applied:

    >>> spectrum = cp.fft.rfft(samples * cp.windows.hann(len(samples), sym=False))

For spectral analysis periodic windows (sym=False) are used, for the design
of FIR filters symmetric windows (sym=True, the default).
"""
import math
from typing import Callable, Sequence

__all__ = ["general_cosine", "boxcar", "hann", "hamming", "blackman", "blackmanharris",
           "flattop", "bartlett", "kaiser", "get_window"]


def _check(m: int) -> None:
    if m < 1:
        raise ValueError(f"Window length must be at least 1, got {m}")


def _symmetric(m: int, sym: bool, f: Callable[[float], float]) -> list[float]:
    """Window of m elements by f(x) with x = 0 to 1 over the symmetric window.
    A periodic window is the symmetric window of m + 1 elements without the
    last element. A window of one element is [1.0] (like scipy)."""
    _check(m)
    if m == 1:
        return [1.0]
    size = m if sym else m + 1
    return [f(i / (size - 1)) for i in range(m)]


def general_cosine(m: int, a: Sequence[float], sym: bool = True) -> list[float]:
    """
    Generic weighted sum of cosine terms: sum_k (-1)^k a_k cos(2 pi k x) with
    x = 0 to 1 over the window.

    Arguments:
        m: Number of elements
        a: Weights a_k of the cosine terms
        sym: True for a symmetric window (filter design), False for a
            periodic window (spectral analysis)
    """
    return _symmetric(m, sym, lambda x: sum((-1) ** k * c * math.cos(2.0 * math.pi * k * x) for k, c in enumerate(a)))


def boxcar(m: int, sym: bool = True) -> list[float]:
    """Rectangular window (all elements 1)"""
    _check(m)
    return [1.0] * m


def hann(m: int, sym: bool = True) -> list[float]:
    """Hann window: 0.5 - 0.5 cos(2 pi x)"""
    return general_cosine(m, (0.5, 0.5), sym)


def hamming(m: int, sym: bool = True) -> list[float]:
    """Hamming window: 0.54 - 0.46 cos(2 pi x)"""
    return general_cosine(m, (0.54, 0.46), sym)


def blackman(m: int, sym: bool = True) -> list[float]:
    """Blackman window: 0.42 - 0.5 cos(2 pi x) + 0.08 cos(4 pi x)"""
    return general_cosine(m, (0.42, 0.5, 0.08), sym)


def blackmanharris(m: int, sym: bool = True) -> list[float]:
    """Minimum 4-term Blackman-Harris window (side lobes below -92 dB)"""
    return general_cosine(m, (0.35875, 0.48829, 0.14128, 0.01168), sym)


def flattop(m: int, sym: bool = True) -> list[float]:
    """Flat top window: a flat pass band for the measurement of amplitudes
    between the frequency bins"""
    return general_cosine(m, (0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368), sym)


def bartlett(m: int, sym: bool = True) -> list[float]:
    """Bartlett (triangular) window with zeros at both ends"""
    return _symmetric(m, sym, lambda x: 1.0 - abs(2.0 * x - 1.0))


def _i0(x: float) -> float:
    """Modified Bessel function of the first kind of order 0 (power series)"""
    term = total = 1.0
    k = 1
    while term > total * 1e-17:
        term *= (x / (2.0 * k)) ** 2
        total += term
        k += 1
    return total


def kaiser(m: int, beta: float, sym: bool = True) -> list[float]:
    """
    Kaiser window: I0(beta sqrt(1 - (2 x - 1)^2)) / I0(beta).

    Arguments:
        m: Number of elements
        beta: Shape: 0 is rectangular, 5 is similar to a Hamming window, 8.6
            to a Blackman window
        sym: True for a symmetric window, False for a periodic window
    """
    return _symmetric(m, sym, lambda x: _i0(beta * math.sqrt(max(0.0, 1.0 - (2.0 * x - 1.0) ** 2))) / _i0(beta))


_WINDOWS: dict[str, Callable[[int, bool], list[float]]] = {
    'boxcar': boxcar,
    'rectangular': boxcar,
    'hann': hann,
    'hamming': hamming,
    'blackman': blackman,
    'blackmanharris': blackmanharris,
    'flattop': flattop,
    'bartlett': bartlett,
}


def get_window(window: str | tuple[str, float], m: int, fftbins: bool = True) -> list[float]:
    """
    Window by its name (like scipy.signal.get_window).

    Arguments:
        window: 'boxcar' (or 'rectangular'), 'hann', 'hamming', 'blackman',
            'blackmanharris', 'flattop', 'bartlett' or ('kaiser', beta)
        m: Number of elements
        fftbins: True for a periodic window (spectral analysis), False for
            a symmetric window (filter design)
    """
    if isinstance(window, tuple):
        name, param = window
        if name != 'kaiser':
            raise ValueError(f"Window {name!r} takes no parameter")
        return kaiser(m, param, sym=not fftbins)
    if window == 'kaiser':
        raise ValueError("The kaiser window requires a beta parameter: ('kaiser', beta)")
    if window not in _WINDOWS:
        raise ValueError(f"Unknown window {window!r}, available: {', '.join(_WINDOWS)}, ('kaiser', beta)")
    return _WINDOWS[window](m, not fftbins)
