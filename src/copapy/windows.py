"""
Window functions for spectral analysis and filter design, with the interface
of scipy.signal.windows. The windows are computed at trace time in double
precision and returned as list of floats, they generate no code until they
are applied:

    >>> spectrum = cp.fft.rfft(samples * cp.windows.hann(len(samples), sym=False))

For spectral analysis periodic windows (sym=False) are used, for the design
of FIR filters symmetric windows (sym=True, the default).
"""
from ._windows import (
    general_cosine,
    boxcar,
    hann,
    hamming,
    blackman,
    blackmanharris,
    flattop,
    bartlett,
    kaiser,
    get_window,
)

__all__ = [
    "general_cosine",
    "boxcar",
    "hann",
    "hamming",
    "blackman",
    "blackmanharris",
    "flattop",
    "bartlett",
    "kaiser",
    "get_window",
]
