"""Tests for cp.windows compared to scipy.signal.windows"""
import pytest

import copapy as cp
from copapy import windows

NAMES = ['boxcar', 'hann', 'hamming', 'blackman', 'blackmanharris', 'flattop', 'bartlett']


@pytest.mark.parametrize('name', NAMES)
@pytest.mark.parametrize('m', [1, 2, 5, 16])
@pytest.mark.parametrize('sym', [True, False])
def test_scipy_reference(name: str, m: int, sym: bool) -> None:
    signal = pytest.importorskip('scipy.signal')
    ref = getattr(signal.windows, name)(m, sym=sym)
    assert getattr(windows, name)(m, sym=sym) == pytest.approx(list(ref), abs=1e-12)
    assert windows.get_window(name, m, fftbins=not sym) == pytest.approx(list(ref), abs=1e-12)


@pytest.mark.parametrize('beta', [0.0, 5.0, 8.6, 14.0])
@pytest.mark.parametrize('sym', [True, False])
def test_kaiser(beta: float, sym: bool) -> None:
    signal = pytest.importorskip('scipy.signal')
    ref = signal.windows.kaiser(9, beta, sym=sym)
    assert windows.kaiser(9, beta, sym=sym) == pytest.approx(list(ref), abs=1e-12)
    assert windows.get_window(('kaiser', beta), 9, fftbins=not sym) == pytest.approx(list(ref), abs=1e-12)


def test_properties() -> None:
    """Without scipy: symmetric windows are symmetric, the periodic window is the
    symmetric window of m + 1 elements without the last one"""
    for name in NAMES:
        w = getattr(windows, name)(9)
        assert w == pytest.approx(w[::-1], abs=1e-15)
        assert getattr(windows, name)(8, sym=False) == pytest.approx(w[:8], abs=1e-15)
    assert windows.hann(5) == pytest.approx([0.0, 0.5, 1.0, 0.5, 0.0])
    assert windows.get_window('rectangular', 3) == [1.0, 1.0, 1.0]


def test_errors() -> None:
    with pytest.raises(ValueError):
        windows.hann(0)
    with pytest.raises(ValueError):
        windows.get_window('unknown', 8)
    with pytest.raises(ValueError):
        windows.get_window('kaiser', 8)
    with pytest.raises(ValueError):
        windows.get_window(('hann', 1.0), 8)


def test_firwin_window_names() -> None:
    """firwin takes the windows of get_window, also with a parameter"""
    signal = pytest.importorskip('scipy.signal')
    ref = signal.firwin(15, 0.3, window=('kaiser', 6.0))
    assert cp.filters.firwin(15, 0.3, window=('kaiser', 6.0)) == pytest.approx(list(ref), abs=1e-12)
    ref = signal.firwin(15, 0.3, window='blackmanharris')
    assert cp.filters.firwin(15, 0.3, window='blackmanharris') == pytest.approx(list(ref), abs=1e-12)


def test_windowed_spectrum() -> None:
    """A periodic Hann window of a sine at a bin frequency leaks into the two neighbor bins only"""
    import math
    n = 16
    x = cp.tensor([cp.value(math.cos(2 * math.pi * 3 * j / n)) for j in range(n)])
    mag = abs(cp.fft.rfft(x * windows.hann(n, sym=False)))
    tg = cp.Target()
    tg.compile(mag)
    tg.run()
    got = list(tg.read_value(mag).values)
    assert got == pytest.approx([0, 0, n / 8, n / 4, n / 8, 0, 0, 0, 0], abs=1e-5)
