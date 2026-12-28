"""64 bit fixed-point numbers: a constant resolution over a large range.

A fixed64 number is a signed 64 bit count of 2^-32 units (Q31.32): the
resolution is 2^-32 (2.3e-10) in the range from -2^31 to 2^31 - 2^-32.

- fixed64 + fixed64 and fixed64 - fixed64 are exact fixed64 numbers.
- Other operands of +, - and comparisons are converted to fixed64 first. Each
  number is rounded once to the nearest multiple of 2^-32 (ties to even):
  Python numbers from their exact number, float values from float32. Ints are
  always exact.
- a.sub_to_float(b) is the difference a - b as float: the exact difference
  rounded once to float32.
- Comparisons of fixed64 numbers are exact (by the sign of the exact
  difference).

Results outside of the range saturate. Python numbers outside of the range
raise an OverflowError, float values computed on the target saturate at
+-(2^31 - 2^-32). There is no nan: a float value of nan is converted to 0.

Other operations (e.g. a multiplication) are done with floats, converted by
sub_to_float or to_float.

Each number is stored as two int32 words [lo, hi] (lo holds the unsigned low
32 bits, hi the signed high 32 bits) in an int array.
"""
import math
import numbers
from dataclasses import dataclass
from fractions import Fraction
from decimal import Decimal
from typing import Any, Sequence
from ._basic_types import value, Net, ArrayNet, ArrayDelay, ArrayOp, ArrayPack, ArrayElement, value_from_number, to_float
from ._arrays import array, ArrayType, _add_array_op, _flatten, _nest, _size, broadcast_shapes, IndexLike
from ._tensors import tensor

FRAC_BITS = 32
"""Number of fractional bits: the resolution is 2^-FRAC_BITS"""

_SCALE = 1 << FRAC_BITS
_RAW_MIN = -(1 << 63)
_RAW_MAX = (1 << 63) - 1

MAX_SCALE = 1 << 24
"""Largest scale of from_scaled_int and to_scaled_int: ints up to 2^24 are exact
as float32"""


def raw_from_number(x: Any) -> int:
    """Count of 2^-32 units of a number: the exact number rounded once to the
    nearest count (ties to even)

    Arguments:
        x: int, float, Fraction, Decimal or a decimal string (e.g. '1234567.0001')
    """
    if isinstance(x, bool):
        raise TypeError("A bool is no fixed64 number")
    if isinstance(x, numbers.Integral):
        raw = int(x) << FRAC_BITS
    else:
        if isinstance(x, numbers.Real) and not isinstance(x, Fraction):
            if not math.isfinite(float(x)):
                raise ValueError(f"{x} is no finite number")
            x = float(x)
        elif not isinstance(x, Fraction | Decimal | str):
            raise TypeError(f"Unsupported type for a fixed64 number: {type(x).__name__}")
        raw = round(Fraction(x) * _SCALE)
    if not _RAW_MIN <= raw <= _RAW_MAX:
        raise OverflowError(f"{x} is out of the range of fixed64 numbers (-2^31 to 2^31 - 2^-32)")
    return raw


def _split_words(raw: Sequence[int]) -> list[int]:
    """Flat int32 words [lo, hi] of the counts"""
    ret: list[int] = []
    for r in raw:
        lo = r & 0xFFFFFFFF
        ret += [lo - (1 << 32) if lo >= 1 << 31 else lo, r >> 32]
    return ret


def _join_words(words: Sequence[int]) -> list[int]:
    """Counts of flat int32 words [lo, hi]"""
    return [(lo & 0xFFFFFFFF) | (hi << 32) for lo, hi in zip(words[0::2], words[1::2])]


def _word_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    return (*shape, 2)


_zero_words: dict[int, array[int]] = {}


def _zeros(n: int) -> array[int]:
    """Words of n zeros (shared, not writable by the user)"""
    if n not in _zero_words:
        _zero_words[n] = array([0] * (2 * n), 'int')
    return _zero_words[n]


def _to_tensor(arr: array[Any], shape: tuple[int, ...]) -> tensor[Any]:
    """Elements of a result as tensor in the shape of the fixed64 operands"""
    if not shape:
        return tensor(arr.element(0))  # An array has at least one dimension when it is read
    return tensor._from_array(arr.reshape(*shape))


@dataclass(frozen=True)
class _Element:
    """Element of a fixed64: references to its words, no code is generated"""
    lo: value[int]
    hi: value[int]
    raw: int | None  # Count if the number is known at trace time


def _elements(x: Any) -> tuple[list[Any], tuple[int, ...]]:
    """Flat list of the elements of x and the shape of x. The elements are
    numbers, copapy values and _Element for a fixed64. The items of a sequence
    can have different types but not different shapes."""
    if isinstance(x, fixed64):
        words = x.words.flatten()
        raw = x._raw or (None,) * x.size
        return [_Element(words.element(2 * i), words.element(2 * i + 1), r) for i, r in enumerate(raw)], x.shape
    if isinstance(x, ArrayType):
        return list(x.values), x.shape
    if isinstance(x, array):
        return [x.element(i) for i in range(x.size)], x.shape
    if not isinstance(x, Sequence) or isinstance(x, str | bytes):
        return [x], ()
    if not x:
        raise ValueError("Empty fixed64 arrays are not supported")
    items = [_elements(v) for v in x]
    item_shape = items[0][1]
    if any(shape != item_shape for _, shape in items):
        raise ValueError("All elements must have consistent shape")
    return [v for flat, _ in items for v in flat], (len(x), *item_shape)


def _sub_elements(flat: Sequence[int], shape: tuple[int, ...], keys: Sequence[Any]) -> list[int]:
    """Elements selected by indices and slices of the leading dimensions"""
    if not keys:
        return list(flat)
    step = len(flat) // shape[0]
    rows = range(shape[0])[keys[0]]
    return [v for i in ([rows] if isinstance(rows, int) else rows)
            for v in _sub_elements(flat[i * step:(i + 1) * step], shape[1:], keys[1:])]


def _runtime_floats(x: Any) -> tuple[array[float], tuple[int, ...]] | None:
    """Elements of x as float array and their shape if x has the type float and
    is computed on the target. None for sequences with other elements than
    float values, operands converted without float32 (numbers known at trace
    time and ints) and unsupported types."""
    if isinstance(x, value):
        return (array([x], 'float'), ()) if x.dtype == 'float' else None
    if isinstance(x, array):
        return (x, x.shape) if x.dtype == 'float' else None
    if isinstance(x, ArrayType):
        if x._is_constant() or x.dtype != 'float':
            return None
        return x._force_array(), x.shape
    if isinstance(x, Sequence) and not isinstance(x, str | bytes):
        flat, shape = _elements(x)
        if all(isinstance(v, value) and v.dtype == 'float' for v in flat):
            return array(flat, 'float'), shape
    return None


class fixed64:
    """64 bit fixed-point number or n-dimensional array of fixed-point numbers
    with a resolution of 2^-32 in the range from -2^31 to 2^31 - 2^-32 (Q31.32).

    Sums and differences of fixed64 numbers are exact and saturate outside of
    the range, comparisons are exact. Other operands are converted to fixed64
    first. The difference as float is computed by sub_to_float:

        >>> a = cp.fixed64(['4000000.0001', 2.5])
        >>> b = a + x  # x is a float vector, b is a fixed64
        >>> c = b - a  # Exact difference as fixed64
        >>> d = b.sub_to_float(a)  # Exact difference rounded to float

    A fixed64 of Python numbers is a variable on the target (like a value of a
    number): it can be overwritten by Target.write_value. The numbers can be
    int, float, Fraction, Decimal or decimal strings. Copapy values are
    converted at runtime, float values from float32. Each number is rounded
    once to the nearest multiple of 2^-32, ints are exact: '0.1' has an error
    of up to 2^-33 (1.2e-10), independent of the magnitude of the number.

    A float value of nan is converted to 0 and float values outside of the
    range saturate. Python numbers outside of the range raise an OverflowError,
    also in comparisons.

    Attributes:
        shape: Shape of the numbers, () for a scalar
    """

    def __init__(self, values: Any = 0) -> None:
        """Create fixed64 numbers.

        Arguments:
            values: A number, a copapy value, vector, tensor or array, a
                (nested) sequence of these types and of fixed64 or a fixed64
                (the same numbers without copy: Target.write_value changes both)
        """
        self._raw: tuple[int, ...] | None = None
        self._words: array[int] | None = None
        if isinstance(values, fixed64):
            self.shape: tuple[int, ...] = values.shape
            self._raw, self._words = values._raw, values.words
            return
        floats = _runtime_floats(values)
        if floats is not None:
            arr, self.shape = floats
            self._words = fixed64._add_float_words(_zeros(arr.size), arr, arr.size).reshape(*_word_shape(self.shape))
            return
        self._set_elements(*_elements(values))

    def _set_elements(self, flat: Sequence[Any], shape: tuple[int, ...]) -> None:
        """Set the elements (see _elements)"""
        # Numbers and int values are stored in the words, float values are added
        # to words of 0. So a float value does not affect the other elements.
        words: list[Any] = []
        summands: list[Any] = [0.0] * len(flat)
        known: list[int] = []
        for i, v in enumerate(flat):
            if isinstance(v, _Element):
                words += [v.lo, v.hi]
                if v.raw is not None:
                    known.append(v.raw)
            elif not isinstance(v, value):
                known.append(raw_from_number(v))
                words += _split_words(known[-1:])
            elif v.dtype == 'float':
                words += [0, 0]
                summands[i] = v
            else:
                words += [0, _check_int(v)]
        self.shape = shape
        self._raw = tuple(known) if len(known) == len(flat) else None
        self._words = _sum_words(words, summands).reshape(*_word_shape(shape))

    @classmethod
    def _concat(cls, items: Sequence[Any], axis: int) -> 'fixed64':
        """Fixed64 of the items joined along an existing axis, see cp.concat"""
        parts = [_elements(v) for v in items]
        first = parts[0][1]
        if not -len(first) <= axis < len(first):
            raise ValueError(f"Axis {axis} is out of bounds for the shape {first}")
        axis %= len(first)
        if any(len(s) != len(first) or s[:axis] != first[:axis] or s[axis + 1:] != first[axis + 1:] for _, s in parts):
            raise ValueError(f"Shapes {', '.join(str(s) for _, s in parts)} do not match for axis {axis}")
        outer = _size(first[:axis])
        steps = [len(flat) // outer for flat, _ in parts]
        joined = [v for i in range(outer) for (flat, _), n in zip(parts, steps) for v in flat[i * n:(i + 1) * n]]
        ret = cls.__new__(cls)
        ret._set_elements(joined, (*first[:axis], sum(s[axis] for _, s in parts), *first[axis + 1:]))
        return ret

    @classmethod
    def _from_words(cls, words: array[int], shape: tuple[int, ...]) -> 'fixed64':
        """Fixed64 numbers backed by the words array (shape (*shape, 2))"""
        ret = cls.__new__(cls)
        ret.shape = shape
        ret._raw = None
        ret._words = words.reshape(*_word_shape(shape))
        return ret

    @classmethod
    def _from_raw(cls, raw: Sequence[int], shape: tuple[int, ...]) -> 'fixed64':
        """Fixed64 numbers of the counts of 2^-32 units"""
        assert len(raw) == _size(shape)
        ret = cls.__new__(cls)
        ret.shape = shape
        ret._raw = tuple(raw)
        ret._words = None
        return ret

    @classmethod
    def _from_flat_words(cls, words: Sequence[int], shape: tuple[int, ...]) -> 'fixed64':
        """Fixed64 numbers of int32 words [lo, hi] read from the target"""
        return cls._from_raw(_join_words(words), shape)

    @classmethod
    def from_raw(cls, raw: Any) -> 'fixed64':
        """Fixed64 numbers of the counts of 2^-32 units (ints, also nested sequences)"""
        flat, shape = _flatten(raw)
        if not flat or not all(isinstance(r, int) and not isinstance(r, bool) and _RAW_MIN <= r <= _RAW_MAX for r in flat):
            raise ValueError("The counts must be 64 bit signed ints")
        return cls._from_raw(flat, shape)

    @classmethod
    def from_scaled_int(cls, n: Any, scale: int) -> 'fixed64':
        """The numbers n / scale of the ints n. This is the conversion of
        positions sent as scaled ints, e.g. by a GNSS receiver:

            >>> pos = cp.fixed64.from_scaled_int(ecef_cm, 100)  # cm to m
            >>> lat = cp.fixed64.from_scaled_int(lat_e7, 10**7)  # 1e-7 deg to deg

        The error is below 1e-7 for all int values n. In contrast, the error of
        fixed64(cp.to_float(n) * 0.01) increases with n: it is about 0.5 m for
        a position on the surface of the earth, because n is rounded to float32.

        Python ints are converted at trace time: n / scale is rounded to the
        nearest multiple of 2^-32 and n can exceed the int32 range.

        Arguments:
            n: Int number or int copapy value, vector, tensor or array of ints
                or a (nested) sequence of int numbers and int copapy values
            scale: Number of counts per 1 (100 for n in hundredths), an int
                from 1 to 2^24

        Returns:
            Fixed64 of the shape of n
        """
        _check_scale(scale)
        flat, shape = _elements(n)
        # n / scale = q + r / scale by floor division: q is stored in the words,
        # only the fraction r / scale is a float. r < 2^24 is exact as float.
        words: list[Any] = []
        fractions: list[Any] = []
        for v in flat:
            if isinstance(_check_int(v), value):
                words += [0, v // scale]
                fractions.append(to_float(v % scale) * (1 / scale))
            else:
                words += _split_words([raw_from_number(Fraction(v, scale))])
                fractions.append(0.0)
        if not any(isinstance(v, value) for v in flat):
            return cls._from_raw(_join_words(words), shape)
        return cls._from_words(_sum_words(words, fractions), shape)

    @property
    def words(self) -> array[int]:
        """The int32 words [lo, hi] of the numbers as int array of shape (*shape, 2)"""
        if self._words is None:
            assert self._raw is not None
            self._words = array(_split_words(self._raw), 'int').reshape(*_word_shape(self.shape))
        return self._words

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        """Number of fixed64 numbers"""
        return _size(self.shape)

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("len() of a scalar fixed64 number")
        return self.shape[0]

    def __repr__(self) -> str:
        if self._raw is None:
            return f"fixed64(shape={self.shape})"
        return f"fixed64({self.tolist()!r})"

    def __bool__(self) -> bool:
        raise TypeError("The truth value of a fixed64 number is ambiguous, compare it instead")

    # By identity (like array): defining __eq__ would remove the hash
    __hash__ = object.__hash__

    # NumPy operands on the left side are left to the reflected operators,
    # otherwise NumPy applies its operators to each element
    __array_ufunc__ = None

    # Numbers known at trace time (created from numbers or read from the target)

    def _known_raw(self) -> tuple[int, ...]:
        if self._raw is None:
            raise TypeError("The numbers of a fixed64 computed on the target are not known, "
                            "read them by Target.read_value")
        return self._raw

    @property
    def raw(self) -> Any:
        """Counts of 2^-32 units as int, nested lists of ints for arrays (only
        for numbers known at trace time, e.g. read by Target.read_value)"""
        raw = self._known_raw()
        return raw[0] if not self.shape else _nest(list(raw), self.shape)

    def tolist(self) -> Any:
        """The numbers as Python floats (float64, rounded to nearest), nested
        lists for arrays (only for numbers known at trace time, e.g. read by
        Target.read_value)"""
        values = [r / _SCALE for r in self._known_raw()]
        return values[0] if not self.shape else _nest(values, self.shape)

    def fractions(self) -> Any:
        """The exact numbers as Fractions, nested lists for arrays (only for
        numbers known at trace time, e.g. read by Target.read_value)"""
        values = [Fraction(r, _SCALE) for r in self._known_raw()]
        return values[0] if not self.shape else _nest(values, self.shape)

    def __float__(self) -> float:
        if self.shape:
            raise TypeError("Only a scalar fixed64 number can be converted to float")
        return self._known_raw()[0] / _SCALE

    # Operations

    @staticmethod
    def _add_float_words(words: array[int], floats: array[float], n: int) -> array[int]:
        """Words of the fixed64 numbers plus the floats (n elements)"""
        node = _add_array_op('fx64add_intarr_floatarr', [words.net, floats.net, value_from_number(n).net], 2 * n)
        assert isinstance(node.result, ArrayNet)
        return array._from_net(node.result, (2 * n,), 'int')

    def _broadcast_words(self, shape: tuple[int, ...]) -> array[int]:
        words = self.words
        if shape != self.shape:
            words = words.broadcast_to(_word_shape(shape))
        return words

    def _operand(self, x: Any) -> 'fixed64 | None':
        """The other operand of an operation as fixed64, None for unsupported types"""
        if isinstance(x, fixed64):
            return x
        if isinstance(x, bool | str | bytes):
            return None
        if isinstance(x, numbers.Real | Decimal):  # Also Fraction and NumPy numbers
            # The number for each element, no broadcasting on the target
            return fixed64._from_raw([raw_from_number(x)] * self.size, self.shape)
        return fixed64(x) if isinstance(x, value | array | ArrayType | Sequence) else None

    def _fixed_op(self, op: str, other: 'fixed64') -> 'fixed64':
        """Exact sum (fx64add) or difference (fx64sub) of two fixed64"""
        shape = broadcast_shapes(self.shape, other.shape)
        n = _size(shape)
        node = _add_array_op(f'{op}_intarr_intarr', [self._broadcast_words(shape).net, other._broadcast_words(shape).net,
                                                     value_from_number(n).net], 2 * n)
        assert isinstance(node.result, ArrayNet)
        return fixed64._from_words(array._from_net(node.result, (2 * n,), 'int'), shape)

    def _add_sub(self, other: Any, negative: bool) -> 'fixed64':
        """self + other or self - other (negative)"""
        floats = _runtime_floats(other)
        if floats is None:
            if isinstance(other, int | float) and not isinstance(other, bool) and other == 0:
                return self
            operand = self._operand(other)
            if operand is None:
                ret: fixed64 = NotImplemented
                return ret
            return self._fixed_op('fx64sub' if negative else 'fx64add', operand)

        # Floats are converted and added by one stencil
        if isinstance(other, value):
            # Stored for each element, no broadcasting on the target
            arr, shape = array([-other if negative else other] * self.size, 'float'), self.shape
        else:
            arr, float_shape = floats
            if negative:
                arr = -arr
            shape = broadcast_shapes(self.shape, float_shape)
            if float_shape != shape:
                arr = arr.reshape(*float_shape).broadcast_to(shape)
        return fixed64._from_words(fixed64._add_float_words(self._broadcast_words(shape), arr, _size(shape)), shape)

    def __add__(self, other: Any) -> 'fixed64':
        """Sum as fixed64, other operands than fixed64 are converted first"""
        return self._add_sub(other, negative=False)

    def __radd__(self, other: Any) -> 'fixed64':
        return self._add_sub(other, negative=False)

    def __sub__(self, other: Any) -> 'fixed64':
        """Difference as fixed64, other operands than fixed64 are converted
        first. The difference as float is computed by sub_to_float."""
        return self._add_sub(other, negative=True)

    def __rsub__(self, other: Any) -> 'fixed64':
        operand = self._operand(other)
        if operand is None:
            ret: fixed64 = NotImplemented
            return ret
        return operand._fixed_op('fx64sub', self)

    def __neg__(self) -> 'fixed64':
        return fixed64._from_words(_zeros(self.size), self.shape)._fixed_op('fx64sub', self)

    def _subf(self, other: 'fixed64') -> tensor[float]:
        """self - other as float, exact difference rounded once"""
        shape = broadcast_shapes(self.shape, other.shape)
        n = _size(shape)
        node = _add_array_op('fx64subf_intarr_intarr', [self._broadcast_words(shape).net, other._broadcast_words(shape).net,
                                                        value_from_number(n).net], n)
        assert isinstance(node.result, ArrayNet)
        return _to_tensor(array._from_net(node.result, (n,), 'float'), shape)

    def sub_to_float(self, other: Any) -> tensor[float]:
        """The difference self - other as float: the exact difference rounded
        once to the nearest float32 (ties to even). It does not saturate.

        Arguments:
            other: Fixed64 or an operand converted to fixed64 first (a number,
                copapy value, vector, tensor, array or a sequence)

        Returns:
            Float tensor of the common shape of self and other
        """
        operand = self._operand(other)
        if operand is None:
            raise TypeError(f"Unsupported type for a difference to a fixed64: {type(other).__name__}")
        return self._subf(operand)

    def to_float(self) -> tensor[float]:
        """The numbers rounded to the nearest float32 (ties to even) as tensor.
        The resolution of a float depends on the magnitude, use sub_to_float
        for differences."""
        return self._subf(fixed64._from_words(_zeros(self.size), self.shape))

    def to_scaled_int(self, scale: int) -> tensor[int]:
        """The numbers multiplied by scale as ints, the reverse of
        from_scaled_int:

            >>> ecef_cm = pos.to_scaled_int(100)  # m to cm
            >>> lat_e7 = lat.to_scaled_int(10**7)  # deg to 1e-7 deg

        The exact product is rounded to the nearest int, ties towards +inf
        (round half up). A result outside of the int32 range wraps around.

        Ints converted by from_scaled_int are restored exactly with the same
        scale, if it is at most 5 * 10^6 or if it is 10^7. For other scales the
        result can differ by a few counts, because one count is close to the
        error of from_scaled_int.

        Arguments:
            scale: Number of counts per 1 (100 for a result in hundredths), an
                int from 1 to 2^24

        Returns:
            Int tensor of the shape of the numbers
        """
        _check_scale(scale)
        words = self.words.flatten()
        results = [_scaled_int_of_words(words.element(2 * i), words.element(2 * i + 1), scale) for i in range(self.size)]
        return tensor(results, self.shape)

    def _compare(self, other: Any, op: str) -> Any:
        operand = self._operand(other)
        if operand is None:
            return NotImplemented
        d = self._subf(operand)
        if op == 'lt':
            return d < 0.0
        if op == 'le':
            return d <= 0.0
        if op == 'gt':
            return d > 0.0
        if op == 'ge':
            return d >= 0.0
        if op == 'eq':
            return d == 0.0
        return d != 0.0

    def __lt__(self, other: Any) -> tensor[int]:
        ret: tensor[int] = self._compare(other, 'lt')
        return ret

    def __le__(self, other: Any) -> tensor[int]:
        ret: tensor[int] = self._compare(other, 'le')
        return ret

    def __gt__(self, other: Any) -> tensor[int]:
        ret: tensor[int] = self._compare(other, 'gt')
        return ret

    def __ge__(self, other: Any) -> tensor[int]:
        ret: tensor[int] = self._compare(other, 'ge')
        return ret

    def __eq__(self, other: Any) -> tensor[int]:  # type: ignore[override]
        ret: tensor[int] = self._compare(other, 'eq')
        return ret

    def __ne__(self, other: Any) -> tensor[int]:  # type: ignore[override]
        ret: tensor[int] = self._compare(other, 'ne')
        return ret

    def __getitem__(self, key: 'IndexLike | Sequence[IndexLike]') -> 'fixed64':
        """Number or sub-array by indices and slices of the leading dimensions
        (ints, copapy values or slices), copied by a strided copy stencil.
        Numbers known at trace time are also known in the result, except for
        indices computed at runtime."""
        keys = tuple(key) if isinstance(key, Sequence) else (key,)
        if keys and not self.shape:
            # No IndexError: it would end an iteration, list() would be empty
            raise TypeError("A scalar fixed64 number can not be indexed")
        if len(keys) > self.ndim:
            raise IndexError(f"Too many indices for a fixed64 array of rank {self.ndim}")
        sub = self.words[keys]
        assert isinstance(sub, array)
        ret = fixed64._from_words(sub, sub.shape[:-1])
        if self._raw is not None and not any(isinstance(k, value) for k in keys):
            ret._raw = tuple(_sub_elements(self._raw, self.shape, keys))
        return ret

    @staticmethod
    def _select(flag: value[int], true_result: Any, false_result: Any) -> 'fixed64':
        """true_result for a flag of 1, false_result for 0, both as fixed64 (exact)"""
        a = true_result if isinstance(true_result, fixed64) else fixed64(true_result)
        b = false_result if isinstance(false_result, fixed64) else fixed64(false_result)
        shape = broadcast_shapes(a.shape, b.shape)
        words = a._broadcast_words(shape) * flag + b._broadcast_words(shape) * (1 - flag)
        return fixed64._from_words(words, shape)

    @staticmethod
    def _min_max(x: Any, y: Any, op: str) -> 'fixed64':
        """Smaller ('min') or larger ('max') numbers of x and y, one is a fixed64"""
        a = x if isinstance(x, fixed64) else fixed64(x)
        b = y if isinstance(y, fixed64) else fixed64(y)
        flags = a < b if op == 'min' else a > b
        shape = flags.shape
        if not shape:
            flag = flags.item()
            assert isinstance(flag, value)  # Always computed on the target
            return fixed64._select(value(flag.net, 'int'), a, b)
        # One flag for both words of each number
        mask = flags._force_array()._computed().reshape(*shape, 1).broadcast_to(_word_shape(shape))
        words = a._broadcast_words(shape) * mask + b._broadcast_words(shape) * (1 - mask)
        return fixed64._from_words(words, shape)

    # State of tasks (feedback and delay)

    def _repeated(self, shape: tuple[int, ...]) -> 'fixed64':
        """Numbers of the given shape, all equal to the scalar self (a number)"""
        assert not self.shape
        return fixed64._from_raw(self._known_raw() * _size(shape), shape)

    def _like_raw(self, init: Any) -> tuple[int, ...]:
        """Counts of an initial value for the shape of self: one number for all
        elements or the shape of self"""
        if isinstance(init, value) or (isinstance(init, fixed64) and init._raw is None):
            raise TypeError("Initial values must be numbers, not copapy values")
        f = init if isinstance(init, fixed64) else fixed64(init)
        raw = f._known_raw()
        if f.shape == self.shape:
            return raw
        if not f.shape:
            return raw * self.size
        raise ValueError(f"Initial values of shape {f.shape} for fixed64 numbers of shape {self.shape}")

    def _like_words(self, init: Any) -> list[int]:
        """Flat int32 words [lo, hi] of _like_raw"""
        return _split_words(self._like_raw(init))

    def _state(self) -> tuple['fixed64', ArrayDelay]:
        """Fixed64 numbers of a task state initialized with self (numbers)"""
        if self._raw is None:
            raise TypeError("Initial values must be numbers, not copapy values")
        node = ArrayDelay(_split_words(self._raw), 'int')
        net = ArrayNet('int', node, 2 * self.size)
        return fixed64._from_words(array._from_net(net, (2 * self.size,), 'int'), self.shape), node

    def _delay_input(self) -> ArrayNet:
        """Words net computed for an update of a state, a copy if the words
        are no result of an operation (constant or a state)"""
        net = self.words.net
        if isinstance(net.source, ArrayOp | ArrayPack):
            return net
        elements = [Net('int', ArrayElement(net, i)) for i in range(net.length)]
        return ArrayPack(elements, 'int').result

    def _delayed(self, init: Any) -> 'fixed64':
        """Numbers of the previous run of the task (init at the first run)"""
        node = ArrayDelay(self._like_words(init), 'int', self._delay_input())
        net = ArrayNet('int', node, 2 * self.size)
        return fixed64._from_words(array._from_net(net, (2 * self.size,), 'int'), self.shape)


def _sum_words(words: Sequence[Any], floats: Sequence[Any]) -> array[int]:
    """Flat words [lo, hi] plus one float for each number, without code for the
    sum if all floats are numbers (0.0)"""
    ret = array(words, 'int')
    if any(isinstance(f, value) for f in floats):
        ret = fixed64._add_float_words(ret, array(floats, 'float'), len(floats))
    return ret


def _check_scale(scale: int) -> None:
    if isinstance(scale, bool) or not isinstance(scale, int) or not 1 <= scale <= MAX_SCALE:
        raise ValueError(f"The scale must be an int from 1 to {MAX_SCALE}, not {scale!r}")


def _check_int(v: Any) -> Any:
    """v if it is an int number or an int copapy value"""
    dtype = v.dtype if isinstance(v, value) else type(v).__name__
    if dtype == 'bool':
        raise TypeError("A bool is no fixed64 number")
    if isinstance(v, _Element):
        dtype = 'fixed64'
    if dtype == 'float' or not isinstance(v, int | value):
        raise TypeError(f"Int numbers or int copapy values are required, not {dtype}")
    return v


def _scaled_int_of_words(lo: value[int], hi: value[int], d: int) -> value[int]:
    """round(x * d) of the words [lo, hi] of x by int32 operations (round
    half up): x * d = hi * d + lo * d / 2^32 with lo = a * 2^16 + b.

    For d >= 2^15 the products a * d and b * d exceed the int32 range, so d is
    split into d = d1 * 2^12 + d0 with products up to 2^28. They are summed from
    the lowest one. The bits shifted out can not affect the result, because the
    summands added later have no bits at these positions."""
    if d == 1:
        return hi - (lo >> 31)  # lo >= 2^31 (fraction >= 1/2): + 1
    a = (lo >> 16) & 0xFFFF
    b = lo & 0xFFFF
    if d < 1 << 15:
        return hi * d + ((a * d + ((b * d) >> 16) + 0x8000) >> 16)
    d1, d0 = d >> 12, d & 0xFFF
    s = b * d1 + ((b * d0) >> 12)  # In units of 2^-20
    s = a * d0 + (s >> 4)  # In units of 2^-16
    s = a * d1 + ((s + 0x8000) >> 12)  # In units of 2^-4, 0x8000 is 1/2
    return hi * d + (s >> 4)
