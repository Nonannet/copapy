
from . import value
from typing import Iterable, Any, overload
from ._basic_types import uni, unifloat, uniint, AnyNumLike
from ._helper_types import U



@overload
def mixed_sum(scalars: Iterable[unifloat]) -> unifloat: ...
@overload
def mixed_sum(scalars: Iterable[uniint]) -> uniint: ...
@overload
def mixed_sum(scalars: Iterable[uni[U]]) -> uni[U]: ...
def mixed_sum(scalars: Iterable[AnyNumLike]) -> Any:
    sl = list(scalars)
    return sum(a for a in sl if not isinstance(a, value)) +\
           sum(a for a in sl if isinstance(a, value))


def mixed_homogenize(scalars: Iterable[uni[U]]) -> Iterable[U] | Iterable[value[U]]:
    """Convert all scalars to either python numbers if there are no value types,
    or to value types if there is at least one value type.

    Arguments:
        scalars: Iterable of scalars which can be either
                 python numbers or value types.

    Returns:
        Iterable of scalars homogenized to either all plain values
        or all value types.
    """
    if any(isinstance(val, value) for val in scalars):
        return (value(val) if not isinstance(val, value) else val for val in scalars)
    else:
        return (val for val in scalars if not isinstance(val, value))
