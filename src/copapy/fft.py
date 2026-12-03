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
from ._fft import (
    fft,
    ifft,
    rfft,
    irfft,
    fftfreq,
    rfftfreq,
)

__all__ = [
    "fft",
    "ifft",
    "rfft",
    "irfft",
    "fftfreq",
    "rfftfreq",
]
