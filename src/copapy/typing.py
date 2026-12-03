"""
Type aliases for annotating code that uses copapy, similar to numpy.typing.

Example:
    >>> import copapy as cp
    >>> from copapy.typing import unifloat

    >>> def scale(x: unifloat, k: unifloat = 2.0) -> cp.value[float]:
    ...     return cp.to_float(x) * k
"""

from ._helper_types import TNum
from ._basic_types import NumLike, AnyNumLike, unifloat, uniint, uni
from ._arrays import ArrayType, ArrayLike, ArrayLike1D, IndexLike, NestedSequence
from ._vectors import VecNumLike, VecIntLike, VecFloatLike
from ._tensors import TensorNumLike, TensorIntLike, TensorFloatLike, RealTensorLike
from ._complex import CxScalarLike, CxTensorLike

__all__ = [
    "TNum",
    "NumLike",
    "AnyNumLike",
    "unifloat",
    "uniint",
    "uni",
    "ArrayType",
    "ArrayLike",
    "ArrayLike1D",
    "IndexLike",
    "NestedSequence",
    "VecNumLike",
    "VecIntLike",
    "VecFloatLike",
    "TensorNumLike",
    "TensorIntLike",
    "TensorFloatLike",
    "RealTensorLike",
    "CxScalarLike",
    "CxTensorLike",
]
