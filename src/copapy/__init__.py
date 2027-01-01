"""
Copapy is a Python framework for deterministic, low-latency
realtime computation with automatic differentiation, targeting
hardware applications - for example in the fields of robotics,
aerospace, embedded systems and control systems in general.

Main features:
- Automatic differentiation (reverse-mode)
- Generates optimized machine code
- Highly portable to new architectures
- Small Python package with minimal dependencies

Example usage:
    >>> import copapy as cp

    >>> # Define variables
    >>> a = cp.value(0.25)
    >>> b = cp.value(0.87)

    >>> # Define computations
    >>> c = a + b * 2.0
    >>> d = c ** 2 + cp.sin(a)
    >>> e = cp.sqrt(b)

    >>> # Create a target (default is local), compile and run
    >>> tg = cp.Target()
    >>> tg.compile(c, d, e)
    >>> tg.run()

    >>> # Read the results
    >>> print("Result c:", tg.read_value(c))
    >>> print("Result d:", tg.read_value(d))
    >>> print("Result e:", tg.read_value(e))
"""

from ._target import Target, jit, map_to_buffer, map_to_numpy
from ._tasks import Task, LocalTarget
from ._serial import SerialTarget
from . import devices
from ._basic_types import NumLike, value, generic_sdb
from ._vectors import vector, cross, dot, distance, scalar_projection, angle_between, rotate_vector, vector_projection
from ._quaternion import quaternion
from ._tensors import tensor, zeros, ones, arange, eye, identity, diagonal, concat, ravel, matmul
from ._math import sqrt, abs, sign, sin, cos, tan, tanh, asin, acos, atan, atan2, degrees, radians, log, exp, pow, remainder, clamp, minimum, maximum, min, max
from ._complex import cxvalue, cxtensor
from ._fixed64 import fixed64
from ._casts import cast, to_float, to_int, to_bool, to_byte, pack, unpack
from ._linalg import solve, inv, det, cholesky, solve_triangular, cho_solve, svd
from ._interp import interp, lerp
from ._autograd import grad, jacobian
from ._tensors import tensor as matrix
from ._arrays import array
from ._flow import iif
from ._temporal import delay, integrate, rate, integrate_rotation, angular_rate, feedback, dt
from ._logic import rising, falling, latch, hysteresis, held, released
from ._statemachine import StateMachine, State, ANY, after
from ._ringbuffer import ringbuffer
from ._sorting import sort, argsort
from . import nn
from . import filters
from . import windows
from . import fft
from . import controller
from . import geo
from . import typing
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    __version__: str
else:
    try:
        from ._version import __version__
    except ImportError:
        __version__ = "0.0.0"  # Run "pip install -e ." to generate _version.py

__all__ = [
    "__version__",
    "Target",
    "Task",
    "LocalTarget",
    "SerialTarget",
    "devices",
    "NumLike",
    "value",
    "generic_sdb",
    "iif",
    "delay",
    "integrate",
    "rate",
    "integrate_rotation",
    "angular_rate",
    "feedback",
    "dt",
    "rising",
    "falling",
    "latch",
    "hysteresis",
    "held",
    "released",
    "StateMachine",
    "State",
    "ANY",
    "after",
    "ringbuffer",
    "vector",
    "tensor",
    "matrix",
    "array",
    "identity",
    "zeros",
    "ones",
    "diagonal",
    "arange",
    "matmul",
    "sqrt",
    "abs",
    "sin",
    "sign",
    "cos",
    "tan",
    "tanh",
    "asin",
    "acos",
    "atan",
    "atan2",
    "degrees",
    "radians",
    "log",
    "exp",
    "pow",
    "remainder",
    "clamp",
    "minimum",
    "maximum",
    "min",
    "max",
    "cast",
    "to_float",
    "to_int",
    "to_bool",
    "to_byte",
    "pack",
    "unpack",
    "cross",
    "dot",
    "distance",
    "scalar_projection",
    "angle_between",
    "rotate_vector",
    "vector_projection",
    "quaternion",
    "cxvalue",
    "cxtensor",
    "fixed64",
    "grad",
    "jacobian",
    "solve",
    "inv",
    "det",
    "cholesky",
    "solve_triangular",
    "cho_solve",
    "svd",
    "interp",
    "lerp",
    "eye",
    "concat",
    "ravel",
    "sort",
    "argsort",
    "nn",
    "filters",
    "windows",
    "fft",
    "controller",
    "geo",
    "typing",
    "jit",
    "map_to_buffer",
    "map_to_numpy"
]
