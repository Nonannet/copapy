from . import vector
from . import tensor
from ._vectors import VecNumLike, VecIntLike
from ._tensors import TensorNumLike, TensorIntLike, RealTensorLike
from ._arrays import array, ArrayType
from . import value, NumLike
from typing import TYPE_CHECKING, TypeVar, Any, overload, Callable
from ._basic_types import add_op, uniint, value_from_number, ComplexType, uni, unifloat
from functools import reduce
import builtins
import math
from ._helper_types import U
import copapy as cp

if TYPE_CHECKING:
    from ._complex import cxvalue, cxtensor  # _complex imports this module

T = TypeVar("T", int, float, value[int], value[float])


@overload
def exp(x: float | int) -> float: ...
@overload
def exp(x: value[Any]) -> value[float]: ...
@overload
def exp(x: vector[Any]) -> vector[float]: ...
@overload
def exp(x: tensor[Any]) -> tensor[float]: ...
@overload
def exp(x: array[Any]) -> array[float]: ...
@overload
def exp(x: 'cxvalue') -> 'cxvalue': ...
@overload
def exp(x: 'cxtensor') -> 'cxtensor': ...
def exp(x: Any) -> Any:
    """Exponential function to basis e

    Arguments:
        x: Input value

    Returns:
        result of e**x
    """
    if isinstance(x, ComplexType):
        return x.exp()
    if isinstance(x, value):
        return add_op('exp', [x])
    if isinstance(x, vector | tensor | array):
        return _map1(x, exp, 'exp')
    return float(math.exp(x))


@overload
def log(x: float | int) -> float: ...
@overload
def log(x: value[Any]) -> value[float]: ...
@overload
def log(x: vector[Any]) -> vector[float]: ...
@overload
def log(x: tensor[Any]) -> tensor[float]: ...
@overload
def log(x: array[Any]) -> array[float]: ...
@overload
def log(x: 'cxvalue') -> 'cxvalue': ...
@overload
def log(x: 'cxtensor') -> 'cxtensor': ...
def log(x: Any) -> Any:
    """Logarithm to basis e

    Arguments:
        x: Input value

    Returns:
        result of ln(x)
    """
    if isinstance(x, ComplexType):
        return x.log()
    if isinstance(x, value):
        return add_op('log', [x])
    if isinstance(x, vector | tensor | array):
        return _map1(x, log, 'log')
    return float(math.log(x))


@overload
def pow(x: int, y: int) -> int: ...  # type: ignore[overload-overlap]  # int is also a float for mypy
@overload
def pow(x: float | int, y: float | int) -> float: ...
@overload
def pow(x: value[int], y: uniint) -> value[int]: ...
@overload
def pow(x: int, y: value[int]) -> value[int]: ...
@overload
def pow(x: value[Any], y: NumLike) -> value[float]: ...
@overload
def pow(x: NumLike, y: value[Any]) -> value[float]: ...
@overload
def pow(x: vector[int], y: VecIntLike) -> vector[int]: ...
@overload
def pow(x: uniint, y: vector[int]) -> vector[int]: ...
@overload
def pow(x: vector[Any], y: VecNumLike) -> vector[float]: ...
@overload
def pow(x: VecNumLike, y: vector[Any]) -> vector[float]: ...
@overload
def pow(x: tensor[int], y: TensorIntLike) -> tensor[int]: ...
@overload
def pow(x: TensorIntLike, y: tensor[int]) -> tensor[int]: ...
@overload
def pow(x: tensor[Any], y: TensorNumLike) -> tensor[float]: ...
@overload
def pow(x: TensorNumLike, y: tensor[Any]) -> tensor[float]: ...
@overload
def pow(x: array[int], y: array[int] | uniint) -> array[int]: ...
@overload
def pow(x: uniint, y: array[int]) -> array[int]: ...
@overload
def pow(x: array[Any], y: array[Any] | NumLike) -> array[float]: ...
@overload
def pow(x: NumLike, y: array[Any]) -> array[float]: ...
@overload
def pow(x: 'cxvalue', y: 'cxvalue | complex | NumLike') -> 'cxvalue': ...
@overload
def pow(x: 'complex | NumLike', y: 'cxvalue') -> 'cxvalue': ...
@overload
def pow(x: 'cxtensor', y: Any) -> 'cxtensor': ...
@overload
def pow(x: Any, y: 'cxtensor') -> 'cxtensor': ...
def pow(x: Any, y: Any) -> Any:
    """x to the power of y. The result is an int if both operands are
    int, otherwise a float. An int power is exact up to the wrap around of
    32 bit ints on overflow, a negative int exponent gives 1 / x^-y truncated
    towards zero (0 for ``abs(x) > 1`` and for ``x = 0``).

    Arguments:
        x: Input value
        y: Exponent

    Returns:
        result of x**y
    """
    if isinstance(x, ComplexType | complex) or isinstance(y, ComplexType | complex):
        return x ** y
    if isinstance(x, tensor | array):
        return x ** y
    if isinstance(y, array) or (isinstance(y, tensor) and not isinstance(x, vector)):
        return y.__rpow__(x)
    if isinstance(y, tensor):
        return _map2_tensor(x, y, pow, 'pow')
    if isinstance(x, vector) or isinstance(y, vector):
        return _map2_vector(x, y, pow, 'pow')
    if isinstance(y, int) and 0 <= y < 8:
        if y == 0:
            one = 1.0 if isinstance(x, float) or (isinstance(x, value) and x.dtype == 'float') else 1
            return value_from_number(one) if isinstance(x, value) else one
        m = x
        for _ in range(y - 1):
            m *= x
        return m
    if isinstance(x, value) or isinstance(y, value):
        return add_op('pow', [x, y])
    if isinstance(x, int) and isinstance(y, int):
        return _int_pow(x, y)
    if y == -1.0:
        return 1 / x
    return float(x ** y)


def _int_pow(x: int, y: int) -> int:
    """Int power of numbers like the pow_int_int stencil (without the
    wrap around): a negative exponent gives 1 / x^-y truncated towards zero"""
    if y >= 0:
        return int(x ** y)
    if x == -1:
        return -1 if y % 2 else 1
    return 1 if x == 1 else 0


@overload
def remainder(x: float | int, y: float | int) -> float: ...
@overload
def remainder(x: value[Any], y: NumLike) -> value[float]: ...
@overload
def remainder(x: NumLike, y: value[Any]) -> value[float]: ...
@overload
def remainder(x: vector[Any], y: VecNumLike) -> vector[float]: ...
@overload
def remainder(x: VecNumLike, y: vector[Any]) -> vector[float]: ...
@overload
def remainder(x: tensor[Any], y: TensorNumLike) -> tensor[float]: ...
@overload
def remainder(x: TensorNumLike, y: tensor[Any]) -> tensor[float]: ...
@overload
def remainder(x: array[Any], y: 'array[Any] | NumLike') -> array[float]: ...
@overload
def remainder(x: NumLike, y: array[Any]) -> array[float]: ...
def remainder(x: Any, y: Any) -> Any:
    """Remainder of x / y with the quotient rounded to the nearest integer n
    (ties to even): x - n * y, like math.remainder. The result is in the range
    [-abs(y) / 2, abs(y) / 2]. This wraps an angle or the difference of two
    angles to [-pi, pi]:

        >>> error = cp.remainder(target - angle, 2 * math.pi)

    Unlike for the modulo operator % and for numpy.remainder the sign of the
    result is not the sign of y.

    On the target the quotient must be below 2^22 (4e6). The rounding error is
    about the float32 resolution of x, so the result can exceed the range by
    this error and a quotient close to a tie can be rounded to either side. For
    y = 0 the result is x (like for % with int values), for Python numbers a
    ValueError is raised.

    Arguments:
        x: Dividend
        y: Divisor

    Returns:
        Remainder as float
    """
    if isinstance(x, int | float) and isinstance(y, int | float):
        return math.remainder(x, y)
    for v in (x, y):
        if not isinstance(v, int | float | value | vector | tensor | array):
            raise TypeError(f"remainder is not supported for {type(v).__name__}")

    elements = [v for v in (x, y) if isinstance(v, vector | tensor)]
    if elements:
        is_tensor = any(isinstance(v, tensor) for v in elements)
        constant = not isinstance(x, value) and not isinstance(y, value) and all(v._is_constant() for v in elements)
        if constant or all(v._get_array() is None for v in elements):
            return _map2_tensor(x, y, remainder) if is_tensor else _map2_vector(x, y, remainder)
        a, b = (v._force_array() if isinstance(v, vector | tensor) else v for v in (x, y))
        return (tensor if is_tensor else vector)._from_array(remainder(a, b))

    # The float32 addition rounds the quotient to an integer: the sum is between
    # 2^23 and 2^24, where the resolution is 1. The conversion to int is exact, it
    # makes n a constant for the derivative.
    offset = 1.5 * 2.0 ** 23
    n = cp.to_float(cp.to_int(x / y + offset)) - offset
    return x - n * y


@overload
def sqrt(x: float | int) -> float: ...
@overload
def sqrt(x: value[Any]) -> value[float]: ...
@overload
def sqrt(x: vector[Any]) -> vector[float]: ...
@overload
def sqrt(x: tensor[Any]) -> tensor[float]: ...
@overload
def sqrt(x: array[Any]) -> array[float]: ...
@overload
def sqrt(x: 'cxvalue') -> 'cxvalue': ...
@overload
def sqrt(x: 'cxtensor') -> 'cxtensor': ...
def sqrt(x: Any) -> Any:
    """Square root function

    Arguments:
        x: Input value

    Returns:
        Square root of x
    """
    if isinstance(x, ComplexType):
        return x.sqrt()
    if isinstance(x, value):
        return add_op('sqrt', [x])
    if isinstance(x, vector | tensor | array):
        return _map1(x, sqrt, 'sqrt')
    return float(math.sqrt(x))


@overload
def sin(x: float | int) -> float: ...
@overload
def sin(x: value[Any]) -> value[float]: ...
@overload
def sin(x: vector[Any]) -> vector[float]: ...
@overload
def sin(x: tensor[Any]) -> tensor[float]: ...
@overload
def sin(x: array[Any]) -> array[float]: ...
def sin(x: Any) -> Any:
    """Sine function

    Arguments:
        x: Input value

    Returns:
        Sine of x
    """
    if isinstance(x, value):
        return add_op('sin', [x])
    if isinstance(x, vector | tensor | array):
        return _map1(x, sin, 'sin')
    return math.sin(x)


@overload
def cos(x: float | int) -> float: ...
@overload
def cos(x: value[Any]) -> value[float]: ...
@overload
def cos(x: vector[Any]) -> vector[float]: ...
@overload
def cos(x: tensor[Any]) -> tensor[float]: ...
@overload
def cos(x: array[Any]) -> array[float]: ...
def cos(x: Any) -> Any:
    """Cosine function

    Arguments:
        x: Input value

    Returns:
        Cosine of x
    """
    if isinstance(x, value):
        return add_op('cos', [x])
    if isinstance(x, vector | tensor | array):
        return _map1(x, cos, 'cos')
    return math.cos(x)


@overload
def tan(x: float | int) -> float: ...
@overload
def tan(x: value[Any]) -> value[float]: ...
@overload
def tan(x: vector[Any]) -> vector[float]: ...
@overload
def tan(x: tensor[Any]) -> tensor[float]: ...
@overload
def tan(x: array[Any]) -> array[float]: ...
def tan(x: Any) -> Any:
    """Tangent function

    Arguments:
        x: Input value

    Returns:
        Tangent of x
    """
    if isinstance(x, value):
        return add_op('tan', [x])
    if isinstance(x, vector | tensor | array):
        return _map1(x, tan, 'tan')
    return math.tan(x)


@overload
def atan(x: float | int) -> float: ...
@overload
def atan(x: value[Any]) -> value[float]: ...
@overload
def atan(x: vector[Any]) -> vector[float]: ...
@overload
def atan(x: tensor[Any]) -> tensor[float]: ...
@overload
def atan(x: array[Any]) -> array[float]: ...
def atan(x: Any) -> Any:
    """Inverse tangent function

    Arguments:
        x: Input value

    Returns:
        Inverse tangent of x
    """
    if isinstance(x, value):
        return add_op('atan', [x])
    if isinstance(x, vector | tensor | array):
        return _map1(x, atan, 'atan')
    return math.atan(x)


@overload
def atan2(x: float | int, y: float | int) -> float: ...
@overload
def atan2(x: value[Any], y: NumLike) -> value[float]: ...
@overload
def atan2(x: NumLike, y: value[Any]) -> value[float]: ...
@overload
def atan2(x: vector[float], y: VecNumLike) -> vector[float]: ...
@overload
def atan2(x: VecNumLike, y: vector[float]) -> vector[float]: ...
@overload
def atan2(x: tensor[float], y: TensorNumLike) -> tensor[float]: ...
@overload
def atan2(x: TensorNumLike, y: tensor[float]) -> tensor[float]: ...
@overload
def atan2(x: array[Any], y: 'array[Any] | NumLike') -> array[float]: ...
@overload
def atan2(x: NumLike, y: array[Any]) -> array[float]: ...
def atan2(x: Any, y: Any) -> Any:
    """2-argument arctangent

    Arguments:
        x: Input value
        y: Input value

    Returns:
        Result in radian
    """
    if isinstance(x, array):
        return x._binary_op('atan2', y)
    if isinstance(y, array):
        return y._binary_op('atan2', x, reverse=True)
    if isinstance(x, tensor) or isinstance(y, tensor):
        return _map2_tensor(x, y, atan2, 'atan2')
    if isinstance(x, vector) or isinstance(y, vector):
        return _map2_vector(x, y, atan2, 'atan2')
    if isinstance(x, value) or isinstance(y, value):
        return add_op('atan2', [x, y])
    return math.atan2(x, y)


@overload
def asin(x: float | int) -> float: ...
@overload
def asin(x: value[Any]) -> value[float]: ...
@overload
def asin(x: vector[Any]) -> vector[float]: ...
@overload
def asin(x: tensor[Any]) -> tensor[float]: ...
@overload
def asin(x: array[Any]) -> array[float]: ...
def asin(x: Any) -> Any:
    """Inverse sine function

    Arguments:
        x: Input value

    Returns:
        Inverse sine of x
    """
    if isinstance(x, value):
        return add_op('asin', [x])
    if isinstance(x, vector | tensor | array):
        return _map1(x, asin, 'asin')
    return math.asin(x)


@overload
def acos(x: float | int) -> float: ...
@overload
def acos(x: value[Any]) -> value[float]: ...
@overload
def acos(x: vector[Any]) -> vector[float]: ...
@overload
def acos(x: tensor[Any]) -> tensor[float]: ...
@overload
def acos(x: array[Any]) -> array[float]: ...
def acos(x: Any) -> Any:
    """Inverse cosine function

    Arguments:
        x: Input value

    Returns:
        Inverse cosine of x
    """
    if isinstance(x, value):
        return add_op('acos', [x])
    if isinstance(x, vector | tensor | array):
        return _map1(x, acos, 'acos')
    return math.acos(x)


@overload
def tanh(x: float | int) -> float: ...
@overload
def tanh(x: value[Any]) -> value[float]: ...
@overload
def tanh(x: vector[Any]) -> vector[float]: ...
@overload
def tanh(x: tensor[Any]) -> tensor[float]: ...
@overload
def tanh(x: array[Any]) -> array[float]: ...
def tanh(x: Any) -> Any:
    """Hyperbolic tangent function

    Arguments:
        x: Input value

    Returns:
        Hyperbolic tangent of x
    """
    if isinstance(x, value):
        return add_op('tanh', [x])
    if isinstance(x, vector | tensor | array):
        return _map1(x, tanh, 'tanh')
    return math.tanh(x)


@overload
def degrees(x: float | int) -> float: ...
@overload
def degrees(x: value[Any]) -> value[float]: ...
@overload
def degrees(x: vector[Any]) -> vector[float]: ...
@overload
def degrees(x: tensor[Any]) -> tensor[float]: ...
@overload
def degrees(x: array[Any]) -> array[float]: ...
def degrees(x: Any) -> Any:
    """Convert an angle from radians to degrees

    Arguments:
        x: Angle in radians

    Returns:
        Angle in degrees
    """
    return x * (180.0 / math.pi)


@overload
def radians(x: float | int) -> float: ...
@overload
def radians(x: value[Any]) -> value[float]: ...
@overload
def radians(x: vector[Any]) -> vector[float]: ...
@overload
def radians(x: tensor[Any]) -> tensor[float]: ...
@overload
def radians(x: array[Any]) -> array[float]: ...
def radians(x: Any) -> Any:
    """Convert an angle from degrees to radians

    Arguments:
        x: Angle in degrees

    Returns:
        Angle in radians
    """
    return x * (math.pi / 180.0)


# Debug test stencil, exported by copapy.backend
@overload
def get_42(x: float | int) -> float: ...
@overload
def get_42(x: value[Any]) -> value[float]: ...
def get_42(x: NumLike) -> unifloat:
    """Returns the value representing the constant 42"""
    if isinstance(x, value):
        return add_op('get_42', [x])
    return float((int(x) * 3.0 + 42.0) * 5.0 + 21.0)


@overload
def abs(x: U) -> U: ...
@overload
def abs(x: value[U]) -> value[U]: ...
@overload
def abs(x: vector[U]) -> vector[U]: ...
@overload
def abs(x: tensor[U]) -> tensor[U]: ...
@overload
def abs(x: array[U]) -> array[U]: ...
@overload
def abs(x: 'cxvalue') -> unifloat: ...
@overload
def abs(x: 'cxtensor') -> tensor[float]: ...
def abs(x: Any) -> Any:
    """Absolute value function

    Arguments:
        x: Input value

    Returns:
        Absolute value of x (magnitude of a complex number)
    """
    if isinstance(x, ComplexType):
        return x.__abs__()
    if isinstance(x, value):
        return add_op('abs', [x])
    if isinstance(x, vector | tensor | array):
        return _map1(x, abs, 'abs')
    return (x < 0) * -x + (x >= 0) * x


@overload
def sign(x: U) -> int: ...
@overload
def sign(x: value[U]) -> value[int]: ...
@overload
def sign(x: vector[U]) -> vector[int]: ...
@overload
def sign(x: tensor[U]) -> tensor[int]: ...
@overload
def sign(x: array[U]) -> array[int]: ...
def sign(x: Any) -> Any:
    """Return 1 for positive numbers and -1 for negative numbers.
    For an input of 0 the return value is 0.

    Arguments:
        x: Input value

    Returns:
        -1, 0 or 1
    """
    if isinstance(x, value):
        return add_op('sign', [x])
    if isinstance(x, vector | tensor):
        if x._is_constant() or x._get_array() is None:
            return x.map(sign)
        # Packed: by the array stencils of the comparisons
    return (x > 0) - (x < 0)


@overload
def clamp(x: value[U], min_value: uni[U], max_value: uni[U]) -> value[U]: ...
@overload
def clamp(x: uni[U], min_value: value[U], max_value: uni[U]) -> value[U]: ...
@overload
def clamp(x: uni[U], min_value: uni[U], max_value: value[U]) -> value[U]: ...
@overload
def clamp(x: U, min_value: U, max_value: U) -> U: ...
@overload
def clamp(x: vector[U], min_value: uni[U], max_value: uni[U]) -> vector[U]: ...
@overload
def clamp(x: tensor[U], min_value: uni[U], max_value: uni[U]) -> tensor[U]: ...
@overload
def clamp(x: array[Any], min_value: 'array[Any] | NumLike', max_value: 'array[Any] | NumLike') -> array[Any]: ...
@overload
def clamp(x: 'cp.fixed64', min_value: Any, max_value: Any) -> 'cp.fixed64': ...
def clamp(x: Any, min_value: Any, max_value: Any) -> Any:
    """Clamp function to limit a value between a minimum and maximum.

    The elements of a vector, tensor or array are clamped by array stencils
    for arrays and packed vectors or tensors. For x = nan the result is
    min_value.

    Arguments:
        x: Input value, vector, tensor, array or fixed64
        min_value: Minimum limit
        max_value: Maximum limit

    Returns:
        Clamped value of x
    """
    return minimum(maximum(x, min_value), max_value)


@overload
def minimum(x: U, y: U) -> U: ...
@overload
def minimum(x: value[U], y: uni[U]) -> value[U]: ...
@overload
def minimum(x: uni[U], y: value[U]) -> value[U]: ...
@overload
def minimum(x: vector[U], y: uni[U] | vector[U]) -> vector[U]: ...
@overload
def minimum(x: uni[U] | vector[U], y: vector[U]) -> vector[U]: ...
@overload
def minimum(x: tensor[U], y: uni[U] | tensor[U]) -> tensor[U]: ...
@overload
def minimum(x: uni[U] | tensor[U], y: tensor[U]) -> tensor[U]: ...
@overload
def minimum(x: array[Any], y: 'array[Any] | NumLike') -> array[Any]: ...
@overload
def minimum(x: NumLike, y: array[Any]) -> array[Any]: ...
@overload
def minimum(x: 'cp.fixed64', y: Any) -> 'cp.fixed64': ...
@overload
def minimum(x: Any, y: 'cp.fixed64') -> 'cp.fixed64': ...
def minimum(x: Any, y: Any) -> Any:
    """Minimum function to get the smaller of two values. With a fixed64 the
    comparison and the result are exact, the other operand is converted to
    fixed64.

    Arguments:
        x: First value
        y: Second value

    Returns:
        Minimum of x and y
    """
    if isinstance(x, cp.fixed64) or isinstance(y, cp.fixed64):
        return cp.fixed64._min_max(x, y, 'min')
    if isinstance(x, array):
        return x._binary_op('min', y)
    if isinstance(y, array):
        return y._binary_op('min', x, reverse=True)
    if isinstance(x, tensor) or isinstance(y, tensor):
        return _map2_tensor(x, y, minimum, 'min')
    if isinstance(x, vector) or isinstance(y, vector):
        return _map2_vector(x, y, minimum, 'min')
    if isinstance(x, value) or isinstance(y, value):
        return add_op('min', [x, y])
    return x if x < y else y


@overload
def maximum(x: U, y: U) -> U: ...
@overload
def maximum(x: value[U], y: uni[U]) -> value[U]: ...
@overload
def maximum(x: uni[U], y: value[U]) -> value[U]: ...
@overload
def maximum(x: vector[U], y: uni[U] | vector[U]) -> vector[U]: ...
@overload
def maximum(x: uni[U] | vector[U], y: vector[U]) -> vector[U]: ...
@overload
def maximum(x: tensor[U], y: uni[U] | tensor[U]) -> tensor[U]: ...
@overload
def maximum(x: uni[U] | tensor[U], y: tensor[U]) -> tensor[U]: ...
@overload
def maximum(x: array[Any], y: 'array[Any] | NumLike') -> array[Any]: ...
@overload
def maximum(x: NumLike, y: array[Any]) -> array[Any]: ...
@overload
def maximum(x: 'cp.fixed64', y: Any) -> 'cp.fixed64': ...
@overload
def maximum(x: Any, y: 'cp.fixed64') -> 'cp.fixed64': ...
def maximum(x: Any, y: Any) -> Any:
    """Maximum function to get the larger of two values. With a fixed64 the
    comparison and the result are exact, the other operand is converted to
    fixed64.

    Arguments:
        x: First value
        y: Second value

    Returns:
        Maximum of x and y
    """
    if isinstance(x, cp.fixed64) or isinstance(y, cp.fixed64):
        return cp.fixed64._min_max(x, y, 'max')
    if isinstance(x, array):
        return x._binary_op('max', y)
    if isinstance(y, array):
        return y._binary_op('max', x, reverse=True)
    if isinstance(x, tensor) or isinstance(y, tensor):
        return _map2_tensor(x, y, maximum, 'max')
    if isinstance(x, vector) or isinstance(y, vector):
        return _map2_vector(x, y, maximum, 'max')
    if isinstance(x, value) or isinstance(y, value):
        return add_op('max', [x, y])
    return x if x > y else y


@overload
def min(x: array[U]) -> value[U]: ...
@overload
def min(x: ArrayType[U]) -> uni[U]: ...
def min(x: ArrayType[U] | array[U]) -> Any:
    """Smallest element of a vector, tensor or array.

    Arguments:
        x: Vector, tensor or array

    Returns:
        Minimum of all elements
    """
    return _min_max(x, 'min')


@overload
def max(x: array[U]) -> value[U]: ...
@overload
def max(x: ArrayType[U]) -> uni[U]: ...
def max(x: ArrayType[U] | array[U]) -> Any:
    """Largest element of a vector, tensor or array.

    Arguments:
        x: Vector, tensor or array

    Returns:
        Maximum of all elements
    """
    return _min_max(x, 'max')


def _min_max(x: Any, op: str) -> Any:
    """Reduction by an array stencil for arrays and packed instances, otherwise by
    one scalar operation for each copapy value (constants are reduced at trace time)."""
    if isinstance(x, array):
        return x._min_max(op)
    if not isinstance(x, ArrayType):
        raise TypeError(f"{op} requires a vector, tensor or array, not {type(x).__name__}")
    if not x.values:
        raise ValueError(f"{op} of an empty {type(x).__name__}")
    arr = None if x._is_constant() else x._get_array()
    if arr is not None:
        return arr._min_max(op)
    constants = [v for v in x.values if not isinstance(v, value)]
    start: list[Any] = [getattr(builtins, op)(constants)] if constants else []
    def func(a: Any, b: Any) -> Any:
        return add_op(op, [a, b])
    return reduce(func, start + [v for v in x.values if isinstance(v, value)])


def _map2_vector(self: VecNumLike, other: VecNumLike, func: Callable[[Any, Any], uni[U]],
                 array_op: str | None = None) -> vector[U]:
    """Applies a function to each element of the vector and a second vector or scalar,
    by the array stencil array_op for packed vectors."""
    if array_op:
        ret = None
        if isinstance(self, vector):
            ret = self._try_array_op(other, array_op)
        elif isinstance(other, vector):
            ret = other._try_array_op(self, array_op, reverse=True)
        if ret is not None:
            return ret
    if isinstance(self, vector) and isinstance(other, vector):
        return vector(func(x, y) for x, y in zip(self.values, other.values))
    elif isinstance(self, vector):
        return vector(func(x, other) for x in self.values)
    elif isinstance(other, vector):
        return vector(func(self, x) for x in other.values)
    else:
        return vector([func(self, other)])


def _map1(x: 'RealTensorLike | array[Any]', func: Callable[[Any], Any], op: str) -> Any:
    """Applies a function to each element, by an array stencil for arrays and packed vectors or tensors."""
    if isinstance(x, array):
        return x._unary_op(op)
    arr = None if x._is_constant() else x._get_array()
    if arr is not None:
        return type(x)._from_array(arr._unary_op(op))
    return x.map(func)


def _map2_tensor(self: TensorNumLike, other: TensorNumLike, func: Callable[[Any, Any], uni[U]],
                 array_op: str | None = None) -> tensor[U]:
    """Applies a function to each element of the vector and a second vector or scalar,
    by the array stencil array_op for packed tensors."""
    if isinstance(self, vector):
        self = tensor(self)
    if isinstance(other, vector):
        other = tensor(other)
    if array_op:
        ret = None
        if isinstance(self, tensor):
            ret = self._try_array_op(other, array_op)
        elif isinstance(other, tensor):
            ret = other._try_array_op(self, array_op, reverse=True)
        if ret is not None:
            return ret
    if isinstance(self, tensor) and isinstance(other, tensor):
        assert self.shape == other.shape, "Tensors must have the same shape"
        return tensor([func(x, y) for x, y in zip(self.values, other.values)], self.shape)
    elif isinstance(self, tensor):
        return tensor([func(x, other) for x in self.values], self.shape)
    elif isinstance(other, tensor):
        return tensor([func(self, x) for x in other.values], other.shape)
    else:
        return tensor(func(self, other))
