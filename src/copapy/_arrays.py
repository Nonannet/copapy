from typing import Any, Generic, Literal, Sequence, Iterable, Callable, TypeVar, TypeAlias, overload
from ._basic_types import value, Net, ArrayNet, ArrayConst, ArrayOp, ArrayElement, ArrayPack, \
     NumLike, transl_type, value_from_number, generic_sdb, to_float, add_op, const_reciprocal
from ._helper_types import TNum, BinOp
from ._basic_types import uni, unifloat, uniint


def _flatten(values: Any) -> tuple[list[Any], tuple[int, ...]]:
    """Flatten nested sequences and return the values and the shape"""
    if not isinstance(values, Sequence) or isinstance(values, str):
        return [values], ()
    if not values:
        return [], (0,)
    sub = [_flatten(v) for v in values]
    sub_shape = sub[0][1]
    if any(s[1] != sub_shape for s in sub):
        raise ValueError("All elements must have consistent shape")
    return [v for s in sub for v in s[0]], (len(values),) + sub_shape


def _nest(values: Sequence[Any], shape: tuple[int, ...]) -> list[Any]:
    """Build nested lists from flat values"""
    if len(shape) <= 1:
        return list(values)
    step = len(values) // shape[0]
    return [_nest(values[i * step:(i + 1) * step], shape[1:]) for i in range(shape[0])]


def element_dtype(flat: Iterable[Any]) -> str:
    """Common type of numbers and copapy values (numpy-style promotion): 'float'
    if any element is float, otherwise 'int' if any element is int, otherwise
    'bool'."""
    has_float = has_int = False
    has_any = False
    for v in flat:
        if isinstance(v, value):
            dtype = v.dtype
        elif isinstance(v, bool):
            dtype = 'bool'
        elif isinstance(v, int):
            dtype = 'int'
        elif isinstance(v, float):
            dtype = 'float'
        else:
            raise ValueError("Elements must be numbers or copapy values")
        has_float |= dtype == 'float'
        has_int |= dtype == 'int'
        has_any = True
    if has_float or not has_any:
        return 'float'
    return 'int' if has_int else 'bool'


def convert_element(v: Any, dtype: str) -> Any:
    """Convert a number or copapy value to dtype: numbers directly, int and bool
    values to float by a float_int stencil, bool values to int without code.
    Float elements are not converted to int."""
    if dtype == 'float':
        return to_float(v) if isinstance(v, value) else float(v)
    if dtype == 'int':
        if isinstance(v, value):
            assert v.dtype != 'float', "Float value in int array"
            return v if v.dtype == 'int' else value(v.net, 'int')
        assert not isinstance(v, float), "Float number in int array"
        return int(v)
    if dtype == 'byte':
        if isinstance(v, value) or not 0 <= v <= 255:
            raise ValueError("Elements of a byte array must be numbers from 0 to 255")
        return int(v)
    return v


def _clamped_index(index: value[Any], dim: int) -> 'uniint':
    """Index computed at runtime in the range [0, dim - 1]: negative indices
    count from the end (like Python), then the index is clamped"""
    if transl_type(index.dtype) != 'int':
        raise TypeError(f"Indices must be int values, not {index.dtype}")
    if dim == 1:
        return 0
    if index.dtype == 'bool':
        index = value(index.net, 'int')
    wrapped = index + (index < 0) * dim
    return add_op('min', [add_op('max', [wrapped, 0]), dim - 1])


def _size(shape: Sequence[int]) -> int:
    size = 1
    for d in shape:
        size *= d
    return size


def _contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    strides: list[int] = []
    stride = 1
    for d in reversed(shape):
        strides.insert(0, stride)
        stride *= d
    return tuple(strides)


def broadcast_shapes(shape1: tuple[int, ...], shape2: tuple[int, ...]) -> tuple[int, ...]:
    """Broadcast shape of two shapes following numpy rules"""
    ndim = max(len(shape1), len(shape2))
    padded1 = (1,) * (ndim - len(shape1)) + shape1
    padded2 = (1,) * (ndim - len(shape2)) + shape2
    result: list[int] = []
    for d1, d2 in zip(padded1, padded2):
        if d1 != d2 and d1 != 1 and d2 != 1:
            raise ValueError(f"Incompatible shapes for broadcasting: {shape1} vs {shape2}")
        result.append(d2 if d1 == 1 else d1)
    return tuple(result)


# Number of dimensions supported by the strided copy stencil
COPY_DIMS = 4

# Array operations with a bool result (stored as int)
COMPARISONS = ('gt', 'ge', 'eq', 'ne')


def _add_array_op(typed_op: str, args: list[Net], length: int | None = None, dtype: str | None = None,
                  inplace: bool = False) -> ArrayOp:
    """Add an array stencil, the result is an array of the given length or a scalar.
    The type of the result is defined by the stencil, dtype is only required for
    stencils independent of the element type. An inplace op modifies its first
    argument, the result is the memory of the first argument.

    Byte arrays are only stored: for operations without a stencil for bytes they
    are converted to float if the operation has a float operand, otherwise to int."""
    if typed_op not in generic_sdb.stencil_definitions and 'bytearr' in typed_op:
        target = 'float' if 'float' in typed_op else 'int'
        typed_op = typed_op.replace('bytearr', target + 'arr')
        args = [_from_bytes(a, target) if isinstance(a, ArrayNet) and a.dtype == 'byte' else a for a in args]
    if typed_op not in generic_sdb.stencil_definitions:
        raise NotImplementedError(f"Array operation {typed_op} not available, stencils might need to be rebuilt")
    result_type = generic_sdb.stencil_definitions[typed_op].split('_')[0]
    if result_type == 'void':
        assert dtype, f"Result type of {typed_op} is not defined, stencils might need to be rebuilt"
        result_type = dtype
    return ArrayOp(typed_op, args, result_type, length, inplace)


def _from_bytes(net: ArrayNet, dtype: str) -> ArrayNet:
    """Byte array converted to an int or float array"""
    node = _add_array_op(f"{dtype}_bytearr", [net, value_from_number(net.length).net], net.length)
    assert isinstance(node.result, ArrayNet)
    return node.result

IndexLike: TypeAlias = int | value[int] | slice
"""Index of one dimension: a number, a copapy value (computed at runtime) or a slice"""

NestedSequence: TypeAlias = 'Sequence[uni[TNum]] | Sequence[Sequence[uni[TNum]]] | Sequence[Sequence[Sequence[uni[TNum]]]]'
"""Nested sequences of numbers or copapy values of one type, up to 3 dimensions"""


class array(Generic[TNum]):
    """Homogeneous n-dimensional array stored contiguously (row-major) in the
    target memory. Operations on arrays compile to a array stencil instead of
    one stencil per element, which keeps compile time and code size
    independent of the array size.

    Attributes:
        shape: Size of each dimension.
        dtype: Element type ('int', 'float', 'bool' or 'byte')
        net: Underlying array net in the computation graph.
    """
    @overload
    def __init__(self: 'array[float]', values: Sequence[Any], dtype: Literal['float']) -> None: ...
    @overload
    def __init__(self: 'array[int]', values: Sequence[Any], dtype: Literal['int', 'bool', 'byte']) -> None: ...
    @overload
    def __init__(self: 'array[int]', values: 'NestedSequence[int]', dtype: None = None) -> None: ...
    @overload
    def __init__(self: 'array[float]', values: 'NestedSequence[float]', dtype: None = None) -> None: ...
    @overload
    def __init__(self, values: Sequence[Any], dtype: str | None = None) -> None: ...
    def __init__(self, values: Sequence[Any], dtype: str | None = None) -> None:
        """Create an array from (nested) sequences of numbers or copapy values.
        An array of numbers can be overwritten on the target with Target.write_value.
        An array containing copapy values is filled with the current values on
        each run (one load and store per element).

        Elements of different types are promoted: the array is float if any element
        is float, int elements are converted (int variables by a float_int stencil).
        An array of only bool elements is a bool array (stored as int).

        A 'byte' array stores numbers from 0 to 255 in one byte per element, e.g.
        image data written with Target.write_value. Bytes are only stored: operations
        convert the array to float or int, its elements are read as int values.

        Arguments:
            values: Nested sequences of int or float numbers or copapy values.
            dtype: Element type ('int', 'float', 'bool' or 'byte'), inferred from values if omitted.
        """
        flat, shape = _flatten(values)
        if not shape:
            raise ValueError("Array requires at least one dimension")
        if not flat:
            raise ValueError("Empty arrays are not supported")
        inferred = element_dtype(flat)
        if dtype is None:
            dtype = inferred
        if dtype not in ('int', 'float', 'bool', 'byte'):
            raise ValueError(f"Unsupported array type {dtype}")
        if (dtype in ('int', 'byte') and inferred == 'float') or (dtype == 'bool' and inferred != 'bool'):
            raise ValueError(f"{inferred} elements in a {dtype} array")

        stored = transl_type(dtype)  # Bool is stored as int
        flat = [convert_element(v, stored) for v in flat]
        if any(isinstance(v, value) for v in flat):
            nets = [v.net if isinstance(v, value) else value_from_number(v).net for v in flat]
            self._init(ArrayPack(nets, stored).result, shape, dtype)
        else:
            source = ArrayConst(flat, stored)
            self._init(ArrayNet(stored, source, len(flat)), shape, dtype)

    _export: str | None = None
    """How Target.read_value returns the array: None for nested lists, otherwise
    'buffer', 'numpy' or 'numpy_copy' (set by map_to_buffer and map_to_numpy)"""

    def _init(self, net: ArrayNet, shape: tuple[int, ...], dtype: str | None = None) -> None:
        assert dtype is None or transl_type(dtype) == net.dtype
        self.net = net
        self.shape = shape
        self.dtype = dtype or net.dtype

    @classmethod
    def _from_net(cls, net: ArrayNet, shape: tuple[int, ...], dtype: str | None = None) -> 'array[Any]':
        ret: array[Any] = cls.__new__(cls)
        ret._init(net, shape, dtype)
        return ret

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return self.net.length

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return f"array(shape={self.shape}, dtype={self.dtype})"

    def __bool__(self) -> bool:
        raise TypeError("The truth value of an array is ambiguous")

    def _flat_index(self, key: int | Sequence[int]) -> int:
        indices = (key,) if isinstance(key, int) else tuple(key)
        if len(indices) != self.ndim:
            raise IndexError(f"Expected {self.ndim} indices, got {len(indices)}")
        flat = 0
        for i, dim in zip(indices, self.shape):
            if not -dim <= i < dim:
                raise IndexError(f"Index {i} out of bounds for dimension of size {dim}")
            flat = flat * dim + (i % dim)
        return flat

    def element(self, flat_index: int) -> value[TNum]:
        """Element by its flat index. No code is generated, the element
        is read directly from the array memory. An element of a byte array
        is copied and converted to int."""
        if self.net.dtype == 'byte':
            return self._strided(flat_index, (1,), (1,))._computed().element(0)
        return value(Net(self.net.dtype, ArrayElement(self.net, flat_index)), self.dtype)

    @overload
    def __getitem__(self, key: slice) -> 'array[TNum]': ...
    @overload
    def __getitem__(self, key: 'uniint | Sequence[IndexLike]') -> 'value[TNum] | array[TNum]': ...
    def __getitem__(self, key: 'IndexLike | Sequence[IndexLike]') -> 'value[TNum] | array[TNum]':
        """Get an element (all dimensions indexed) or a sub-array (slices or fewer
        indices than dimensions). Sub-arrays are copied by a strided copy stencil."""
        keys = key if isinstance(key, Sequence) else (key,)
        if len(keys) > self.ndim:
            raise IndexError(f"Too many indices for array of rank {self.ndim}")
        if len(keys) == self.ndim and all(isinstance(k, int) for k in keys):
            return self.element(self._flat_index(keys))  # type: ignore[arg-type]

        strides = _contiguous_strides(self.shape)
        offset: uniint = 0
        shape: list[int] = []
        new_strides: list[int] = []
        for i, k in enumerate(keys):
            dim = self.shape[i]
            if isinstance(k, int):
                if not -dim <= k < dim:
                    raise IndexError(f"Index {k} out of bounds for dimension of size {dim}")
                offset += (k % dim) * strides[i]
            elif isinstance(k, value):
                offset = offset + _clamped_index(k, dim) * strides[i]
            else:
                assert isinstance(k, slice), f"Indices must be integers or slices, not {type(k)}"
                start, stop, step = k.indices(dim)
                offset += start * strides[i]
                shape.append(len(range(start, stop, step)))
                new_strides.append(step * strides[i])
        shape += self.shape[len(keys):]
        new_strides += strides[len(keys):]
        ret = self._strided(offset, tuple(shape), tuple(new_strides))
        return ret.element(0) if not shape else ret

    def _strided(self, offset: 'uniint', shape: tuple[int, ...], strides: tuple[int, ...]) -> 'array[TNum]':
        """New array with the elements at offset + sum(index * stride)"""
        size = _size(shape)
        if size == 0:
            raise ValueError("Empty arrays are not supported")

        # Remove dimensions of size 1 and merge dimensions that are contiguous to each other
        dims: list[tuple[int, int]] = []
        for n, s in zip(shape, strides):
            if n == 1:
                continue
            if dims and dims[-1][1] == s * n:
                dims[-1] = (dims[-1][0] * n, s)
            else:
                dims.append((n, s))

        if isinstance(offset, int) and offset == 0 and size == self.size and (not dims or dims == [(size, 1)]):
            return self.reshape(*shape)  # No copy required
        if len(dims) > COPY_DIMS:
            raise NotImplementedError(f"Strided copy for more than {COPY_DIMS} non-contiguous dimensions")

        dims = [(1, 0)] * (COPY_DIMS - len(dims)) + dims
        params = array([offset] + [n for n, _ in dims] + [s for _, s in dims], 'int')
        copy_op = 'copy8_arr' if self.net.dtype == 'byte' else 'copy32_arr'
        node = _add_array_op(copy_op, [self.net, params.net], size, self.net.dtype)
        assert isinstance(node.result, ArrayNet)
        return array._from_net(node.result, shape, self.dtype)

    def reshape(self, *shape: int) -> 'array[TNum]':
        """Same data with a new shape, a dimension of -1 is inferred."""
        if len(shape) == 1 and isinstance(shape[0], Sequence):
            shape = tuple(shape[0])
        if shape.count(-1) == 1:
            known = -_size(shape)
            if known <= 0 or self.size % known:
                raise ValueError(f"Can not reshape array of size {self.size} into shape {shape}")
            shape = tuple(self.size // known if d == -1 else d for d in shape)
        if _size(shape) != self.size:
            raise ValueError(f"Can not reshape array of size {self.size} into shape {shape}")
        return array._from_net(self.net, tuple(shape), self.dtype)

    def flatten(self) -> 'array[TNum]':
        return self.reshape(self.size)

    def transpose(self, *axes: int) -> 'array[TNum]':
        """Permute the axes (reverse them if no axes are given)."""
        if len(axes) == 1 and isinstance(axes[0], Sequence):
            axes = tuple(axes[0])
        if not axes:
            axes = tuple(range(self.ndim - 1, -1, -1))
        if sorted(axes) != list(range(self.ndim)):
            raise ValueError(f"Invalid axes {axes} for array of rank {self.ndim}")
        strides = _contiguous_strides(self.shape)
        return self._strided(0, tuple(self.shape[a] for a in axes), tuple(strides[a] for a in axes))

    @property
    def T(self) -> 'array[TNum]':
        return self.transpose()

    def broadcast_to(self, shape: Sequence[int]) -> 'array[TNum]':
        """Repeat dimensions of size 1 (numpy broadcasting rules)."""
        shape = tuple(shape)
        if broadcast_shapes(self.shape, shape) != shape:
            raise ValueError(f"Can not broadcast shape {self.shape} to {shape}")
        padded = (1,) * (len(shape) - self.ndim) + self.shape
        strides = (0,) * (len(shape) - self.ndim) + _contiguous_strides(self.shape)
        return self._strided(0, shape, tuple(0 if p == 1 else s for p, s in zip(padded, strides)))

    def _computed(self) -> 'array[Any]':
        """The array with the type of computed results: bool as int (no code),
        byte converted to int"""
        if self.net.dtype == 'byte':
            return array._from_net(_from_bytes(self.net, 'int'), self.shape)
        return self if self.dtype == self.net.dtype else array._from_net(self.net, self.shape)

    def _binary_op(self, op: str, other: 'array[Any] | NumLike', reverse: bool = False) -> 'array[Any]':
        if isinstance(other, array) and other.shape != self.shape:
            shape = broadcast_shapes(self.shape, other.shape)
            return self.broadcast_to(shape)._binary_op(op, other.broadcast_to(shape), reverse)

        if op == 'div' and not reverse and (recip := const_reciprocal(other)) is not None:
            op, other = 'mul', recip  # Multiplication by the reciprocal of a constant divisor

        n = value_from_number(self.size).net
        if isinstance(other, array):
            a, b = (other, self) if reverse else (self, other)
            typed_op = f"{op}_{a.net.dtype}arr_{b.net.dtype}arr"
            args = [a.net, b.net, n]
        elif isinstance(other, value | int | float):
            scalar = other if isinstance(other, value) else value_from_number(other)
            s_dtype = transl_type(scalar.dtype)
            if reverse:
                typed_op = f"{op}_{s_dtype}_{self.net.dtype}arr"
                args = [scalar.net, self.net, n]
            else:
                typed_op = f"{op}_{self.net.dtype}arr_{s_dtype}"
                args = [self.net, scalar.net, n]
        else:
            return NotImplemented
        node = _add_array_op(typed_op, args, self.size)
        assert isinstance(node.result, ArrayNet)
        return array._from_net(node.result, self.shape)

    @overload
    def __add__(self: 'array[int]', other: 'array[int] | uniint') -> 'array[int]': ...
    @overload
    def __add__(self, other: 'array[float] | unifloat') -> 'array[float]': ...
    @overload
    def __add__(self: 'array[float]', other: 'array[Any] | NumLike') -> 'array[float]': ...
    @overload
    def __add__(self, other: 'array[Any] | NumLike') -> 'array[Any]': ...
    def __add__(self, other: 'array[Any] | NumLike') -> Any:
        if isinstance(other, int | float) and other == 0:
            return self._computed()
        return self._binary_op('add', other)

    @overload
    def __radd__(self: 'array[int]', other: 'uniint') -> 'array[int]': ...
    @overload
    def __radd__(self, other: 'unifloat') -> 'array[float]': ...
    @overload
    def __radd__(self: 'array[float]', other: 'NumLike') -> 'array[float]': ...
    @overload
    def __radd__(self, other: 'NumLike') -> 'array[Any]': ...
    def __radd__(self, other: NumLike) -> Any:
        return self + other

    @overload
    def __sub__(self: 'array[int]', other: 'array[int] | uniint') -> 'array[int]': ...
    @overload
    def __sub__(self, other: 'array[float] | unifloat') -> 'array[float]': ...
    @overload
    def __sub__(self: 'array[float]', other: 'array[Any] | NumLike') -> 'array[float]': ...
    @overload
    def __sub__(self, other: 'array[Any] | NumLike') -> 'array[Any]': ...
    def __sub__(self, other: 'array[Any] | NumLike') -> Any:
        if isinstance(other, int | float) and other == 0:
            return self._computed()
        return self._binary_op('sub', other)

    @overload
    def __rsub__(self: 'array[int]', other: 'uniint') -> 'array[int]': ...
    @overload
    def __rsub__(self, other: 'unifloat') -> 'array[float]': ...
    @overload
    def __rsub__(self: 'array[float]', other: 'NumLike') -> 'array[float]': ...
    @overload
    def __rsub__(self, other: 'NumLike') -> 'array[Any]': ...
    def __rsub__(self, other: NumLike) -> Any:
        return self._binary_op('sub', other, reverse=True)

    @overload
    def __mul__(self: 'array[int]', other: 'array[int] | uniint') -> 'array[int]': ...
    @overload
    def __mul__(self, other: 'array[float] | unifloat') -> 'array[float]': ...
    @overload
    def __mul__(self: 'array[float]', other: 'array[Any] | NumLike') -> 'array[float]': ...
    @overload
    def __mul__(self, other: 'array[Any] | NumLike') -> 'array[Any]': ...
    def __mul__(self, other: 'array[Any] | NumLike') -> Any:
        if isinstance(other, int | float) and other == 1:
            return self._computed()
        return self._binary_op('mul', other)

    @overload
    def __rmul__(self: 'array[int]', other: 'uniint') -> 'array[int]': ...
    @overload
    def __rmul__(self, other: 'unifloat') -> 'array[float]': ...
    @overload
    def __rmul__(self: 'array[float]', other: 'NumLike') -> 'array[float]': ...
    @overload
    def __rmul__(self, other: 'NumLike') -> 'array[Any]': ...
    def __rmul__(self, other: NumLike) -> Any:
        return self * other

    def __truediv__(self, other: 'array[Any] | NumLike') -> 'array[float]':
        return self._binary_op('div', other)

    def __rtruediv__(self, other: NumLike) -> 'array[float]':
        return self._binary_op('div', other, reverse=True)

    def __neg__(self) -> 'array[TNum]':
        return self._binary_op('mul', -1)

    @overload
    def __pow__(self: 'array[int]', other: 'array[int] | uniint') -> 'array[int]': ...
    @overload
    def __pow__(self, other: 'array[float] | unifloat') -> 'array[float]': ...
    @overload
    def __pow__(self: 'array[float]', other: 'array[Any] | NumLike') -> 'array[float]': ...
    @overload
    def __pow__(self, other: 'array[Any] | NumLike') -> 'array[Any]': ...
    def __pow__(self, other: 'array[Any] | NumLike') -> Any:
        if isinstance(other, int) and not isinstance(other, bool) and 1 <= other < 8:
            ret: array[Any] = self._computed()
            for _ in range(other - 1):
                ret = ret * self
            return ret
        return self._binary_op('pow', other)

    @overload
    def __rpow__(self: 'array[int]', other: 'uniint') -> 'array[int]': ...
    @overload
    def __rpow__(self, other: 'unifloat') -> 'array[float]': ...
    @overload
    def __rpow__(self: 'array[float]', other: 'NumLike') -> 'array[float]': ...
    @overload
    def __rpow__(self, other: 'NumLike') -> 'array[Any]': ...
    def __rpow__(self, other: NumLike) -> Any:
        return self._binary_op('pow', other, reverse=True)

    def __gt__(self, other: 'array[Any] | NumLike') -> 'array[int]':
        return self._binary_op('gt', other)

    def __lt__(self, other: 'array[Any] | NumLike') -> 'array[int]':
        return self._binary_op('gt', other, reverse=True)

    def __ge__(self, other: 'array[Any] | NumLike') -> 'array[int]':
        return self._binary_op('ge', other)

    def __le__(self, other: 'array[Any] | NumLike') -> 'array[int]':
        return self._binary_op('ge', other, reverse=True)

    def __eq__(self, other: 'array[Any] | NumLike') -> 'array[int]':  # type: ignore[override]
        return self._binary_op('eq', other)

    def __ne__(self, other: 'array[Any] | NumLike') -> 'array[int]':  # type: ignore[override]
        return self._binary_op('ne', other)

    __hash__ = object.__hash__

    def __abs__(self) -> 'array[TNum]':
        return self._unary_op('abs')

    def _unary_op(self, op: str) -> 'array[Any]':
        """Element-wise function: sqrt, exp, log, sin, cos, tan, asin, acos,
        atan, tanh (float result) or abs (result of the element type)"""
        n = value_from_number(self.size).net
        node = _add_array_op(f"{op}_{self.net.dtype}arr", [self.net, n], self.size)
        assert isinstance(node.result, ArrayNet)
        return array._from_net(node.result, self.shape)

    @overload
    def sum(self, axis: None = None, keepdims: bool = False) -> value[TNum]: ...
    @overload
    def sum(self, axis: int | Sequence[int], keepdims: bool = False) -> 'value[TNum] | array[TNum]': ...
    def sum(self, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Any:
        """Sum of all elements or along the given axis or axes.

        Arguments:
            axis: Axis or axes to sum along, all elements are summed if None.
            keepdims: Keep the summed dimensions with size 1 (only with axis).

        Returns:
            Value if all axes are summed, otherwise an array with reduced dimensions.
        """
        if axis is None:
            n = value_from_number(self.size).net
            node = _add_array_op(f"sum_{self.net.dtype}arr", [self.net, n])
            return value(node.result)

        axes: list[int] = []
        for ax in ((axis,) if isinstance(axis, int) else axis):
            if not -self.ndim <= ax < self.ndim:
                raise ValueError(f"Axis {ax} is out of bounds for array of rank {self.ndim}")
            if ax % self.ndim not in axes:
                axes.append(ax % self.ndim)
        axes.sort()
        if len(axes) == self.ndim:
            total = self.sum()
            return array([total]).reshape(*((1,) * self.ndim)) if keepdims else total

        # Axes next to each other are summed by a single stencil
        groups: list[list[int]] = []
        for ax in axes:
            if groups and groups[-1][1] == ax - 1:
                groups[-1][1] = ax
            else:
                groups.append([ax, ax])

        net = self.net
        shape = list(self.shape)
        for first, last in reversed(groups):
            m, k, n_inner = _size(shape[:first]), _size(shape[first:last + 1]), _size(shape[last + 1:])
            shape[first:last + 1] = [1] * (last + 1 - first)
            if k > 1:
                dims = array([m, k, n_inner], 'int')
                node = _add_array_op(f"sumaxis_{net.dtype}arr", [net, dims.net], m * n_inner)
                assert isinstance(node.result, ArrayNet)
                net = node.result
        if not keepdims:
            shape = [d for i, d in enumerate(shape) if i not in axes]
        return array._from_net(net, tuple(shape))

    def min(self) -> value[TNum]:
        """Smallest element."""
        return self._min_max('min')

    def max(self) -> value[TNum]:
        """Largest element."""
        return self._min_max('max')

    def _min_max(self, op: str) -> value[TNum]:
        if self.net.dtype == 'byte':
            return self._computed()._min_max(op)
        n = value_from_number(self.size).net
        node = _add_array_op(f"{op}_{self.net.dtype}arr", [self.net, n])
        return value(node.result, self.dtype)

    def sort(self) -> 'array[TNum]':
        """Sorted copy of a 1D array. A sorting network is used: the execution
        time only depends on the number of elements, not on the values."""
        self._check_1d('sort')
        if self.net.dtype == 'byte':
            return self._computed().sort()
        n = value_from_number(self.size).net
        node = _add_array_op(f"sort_{self.net.dtype}arr", [self.net, n], self.size)
        assert isinstance(node.result, ArrayNet)
        return array._from_net(node.result, self.shape, self.dtype)

    def argsort(self) -> 'array[int]':
        """Indices that sort a 1D array, equal elements in order of their index
        (like a stable sort). The execution time only depends on the number of
        elements, not on the values."""
        self._check_1d('argsort')
        n = value_from_number(self.size).net
        node = _add_array_op(f"argsort_{self.net.dtype}arr", [self.net, n], self.size)
        assert isinstance(node.result, ArrayNet)
        return array._from_net(node.result, self.shape)

    def _check_1d(self, name: str) -> None:
        if self.ndim != 1:
            raise ValueError(f"{name} requires a 1D array, got shape {self.shape}")

    @overload
    def dot(self: 'array[int]', other: 'array[int]') -> 'value[int]': ...
    @overload
    def dot(self, other: 'array[float]') -> 'value[float]': ...
    @overload
    def dot(self: 'array[float]', other: 'array[Any]') -> 'value[float]': ...
    @overload
    def dot(self, other: 'array[Any]') -> 'value[Any]': ...
    def dot(self, other: 'array[Any]') -> Any:
        """Dot product of two arrays with the same number of elements."""
        if other.size != self.size:
            raise ValueError(f"Size mismatch: {self.size} and {other.size}")
        n = value_from_number(self.size).net
        node = _add_array_op(f"dot_{self.net.dtype}arr_{other.net.dtype}arr", [self.net, other.net, n])
        return value(node.result)

    def _matmul(self, other: 'array[Any]') -> Any:
        """Matrix multiplication for 1D and 2D operands (numpy semantics)."""
        if self.ndim == 1 and other.ndim == 1:
            if self.size != other.size:
                raise ValueError(f"Shape mismatch: {self.shape} @ {other.shape}")
            return self.dot(other)
        if self.ndim == 1 and other.ndim == 2:
            ret = self.reshape(1, self.size)._matmul(other)
            assert isinstance(ret, array)
            return ret.reshape(ret.size)
        if self.ndim == 2 and other.ndim == 2:
            m, k = self.shape
            if k != other.shape[0]:
                raise ValueError(f"Shape mismatch: {self.shape} @ {other.shape}")
            n = other.shape[1]
            dims = array([m, k, n], 'int')
            node = _add_array_op(f"matmul_{self.net.dtype}arr_{other.net.dtype}arr",
                                 [self.net, other.net, dims.net], m * n)
            assert isinstance(node.result, ArrayNet)
            return array._from_net(node.result, (m, n))
        if self.ndim == 2 and other.ndim == 1:
            m, n = self.shape
            if n != other.shape[0]:
                raise ValueError(f"Shape mismatch: {self.shape} @ {other.shape}")
            node = _add_array_op(f"matvec_{self.net.dtype}arr_{other.net.dtype}arr",
                                 [self.net, other.net, value_from_number(m).net, value_from_number(n).net],
                                 m)
            assert isinstance(node.result, ArrayNet)
            return array._from_net(node.result, (m,))
        raise NotImplementedError(f"matmul not implemented for shapes {self.shape} @ {other.shape}")

    @overload
    def __matmul__(self: 'array[int]', other: 'array[int]') -> 'value[int] | array[int]': ...
    @overload
    def __matmul__(self, other: 'array[float]') -> 'value[float] | array[float]': ...
    @overload
    def __matmul__(self: 'array[float]', other: 'array[Any]') -> 'value[float] | array[float]': ...
    @overload
    def __matmul__(self, other: 'array[Any]') -> 'value[Any] | array[Any]': ...
    def __matmul__(self, other: 'array[Any]') -> Any:
        """Matrix multiplication for 1D and 2D operands."""
        if not isinstance(other, array):
            return NotImplemented
        return self._matmul(other)

    def get_values(self, data: Sequence[int | float]) -> list[Any]:
        """Nest flat element data according to the array shape"""
        return _nest(data, self.shape)

    @staticmethod
    def flatten_data(data: Iterable[Any] | Sequence[Any]) -> list[Any]:
        return _flatten(data)[0]


TArrayType = TypeVar('TArrayType', bound='ArrayType[Any]')


class ArrayType(Generic[TNum]):
    """Base class for a fixed number of elements that are numbers or
    copapy values.
    """

    pack_threshold: int | None = None
    """Instances are packed if more elements than pack_threshold are copapy values
    or constants other than zero, None disables packing and type promotion"""

    shape: tuple[int, ...]
    """Shape of the elements, e.g. (n,) for a vector"""
    ndim: int
    """Number of dimensions (length of shape)"""

    # The elements are defined by _values if set, otherwise by _array
    _values: tuple[uni[TNum], ...] | None  # Element values
    _array: array[Any] | None  # Packed array
    _element_refs: tuple[value[TNum], ...] | None  # Cached references into _array
    _packed: bool | None  # True/False: always/never use array stencils, None: by pack_threshold
    _dtype: str

    def _set_elements(self, values: Iterable[Any], shape: tuple[int, ...], packed: bool | None = None) -> None:
        """Set the elements, converted to their common type if packing is enabled for the class"""
        self._values = tuple(values)
        self._array = None
        self._element_refs = None
        self._packed = packed
        self.shape = shape
        self.ndim = len(shape)
        dtype = element_dtype(self._values)
        self._dtype = dtype
        if type(self).pack_threshold is not None:
            self._values = tuple(convert_element(v, dtype) for v in self._values)

    def _copy_elements(self, other: 'ArrayType[Any]', packed: bool | None = None) -> None:
        """Take over the elements (and packed array) of another instance"""
        self.shape = other.shape
        self.ndim = other.ndim
        self._dtype = other._dtype
        self._packed = packed
        self._element_refs = None
        if packed is False:
            self._values = other.values
            self._array = None
        else:
            self._values = other._values
            self._array = other._array
            self._element_refs = other._element_refs

    def _init_from_array(self, arr: array[Any], packed: bool | None) -> None:
        """Initialize a new instance from an array without copying the data"""
        if arr.dtype == 'byte':
            raise ValueError("A byte array must be converted to int or float first, e.g. by cp.to_int")
        if packed is False:
            self._set_elements([arr.element(i) for i in range(arr.size)], arr.shape, packed)
        else:
            self._set_array(arr, packed)

    def _set_array(self, arr: array[Any], packed: bool | None = None) -> None:
        """Back the instance by an array, the elements are references to the array memory"""
        self._values = None
        self._array = arr
        self._element_refs = None
        self._packed = packed
        self._dtype = arr.dtype
        self.shape = arr.shape
        self.ndim = arr.ndim

    @classmethod
    def _from_array(cls: type[TArrayType], arr: array[Any], packed: bool | None = None) -> TArrayType:
        """Instance backed by an array, the elements are references to the array memory"""
        ret = cls.__new__(cls)
        ret._set_array(arr, packed)
        return ret

    @property
    def values(self) -> tuple[uni[TNum], ...]:
        """Flat tuple of all elements"""
        if self._values is not None:
            return self._values
        if self._element_refs is None:
            assert self._array is not None
            self._element_refs = tuple(self._array.element(i) for i in range(self._array.size))
        return self._element_refs

    @property
    def dtype(self) -> str:
        """Type of the elements: 'int', 'float' or 'bool'"""
        return self._dtype

    def map(self, func: Callable[[uni[TNum]], Any]) -> 'ArrayType[Any]':
        return self

    def size(self) -> int:
        """Count number of elements over all dimensions.

        Returns:
            Total number of elements.
        """
        return _size(self.shape)

    def homogenize(self: TArrayType) -> TArrayType:
        """Convert all elements to Copapy values if any element is a Copapy value.

        Returns:
            Instance with all elements converted to Copapy values, or self
            if no element is a Copapy value.
        """
        if not any(isinstance(v, value) for v in self.values):
            return self
        return self._like(v if isinstance(v, value) else value(v) for v in self.values)

    def __neg__(self: TArrayType) -> TArrayType:
        arr = None if self._is_constant() else self._get_array()
        if arr is not None:
            return type(self)._from_array(-arr)
        return self._like(-v for v in self.values)

    def _like(self: TArrayType, values: Iterable[Any]) -> TArrayType:
        """New instance of the same class and shape with the given flat elements"""
        ret = type(self).__new__(type(self))
        ret._set_elements(values, self.shape)
        return ret

    def __bool__(self) -> bool:
        raise TypeError(f"The truth value of a {type(self).__name__} is ambiguous, "
                        "compare the .values or the elements instead")

    def _get_array(self, force: bool = False) -> 'array[Any] | None':
        """Packed array of the elements if array stencils are used for them

        Packed are instances with more than pack_threshold elements that are copapy
        values or constants other than zero. Operations with zeros are eliminated
        in the scalar path, so only these elements generate code there.

        Arguments:
            force: Pack an instance containing copapy values independent of
                pack_threshold, constant instances are only packed by the rule above
        """
        threshold = type(self).pack_threshold
        if self._packed is False or (threshold is None and not self._packed) or not self.shape:
            return None
        if self._array is None:
            values = self.values
            if not self._packed and not (force and not self._is_constant()):
                assert threshold is not None
                if sum(1 for v in values if isinstance(v, value) or v != 0) <= threshold:
                    return None
            self._array = array(list(values), self._dtype).reshape(*self.shape)
        return self._array

    def _force_array(self) -> 'array[Any]':
        """Elements as array independent of the pack threshold, constant
        elements are stored as data"""
        arr = self._get_array(force=True)
        if arr is None:
            # Packing disabled for this instance or class or constant elements
            arr = array(list(self.values), self._dtype).reshape(*self.shape)
        return arr

    def _is_constant(self) -> bool:
        """True if all elements are numbers (no copapy values)"""
        return self._values is not None and not any(isinstance(v, value) for v in self._values)

    def _view_array(self) -> 'array[Any] | None':
        """Array for reshaping, transposing and slicing: only if the instance is already
        packed and not made of constants, a copy of constants does not generate code"""
        if self._array is None or self._packed is False:
            return None
        if self._values is not None and not any(isinstance(v, value) for v in self._values):
            return None
        return self._array

    def _packed_array(self) -> 'array[Any] | None':
        """Array holding all elements if the elements are only available
        as array, otherwise None"""
        if self._values is None:
            return self._array
        return None

    def _try_array_op(self: TArrayType, other: Any, op: str, reverse: bool = False) -> TArrayType | None:
        """Element-wise operation with array stencils, None if not applicable.
        The result has the class of self."""
        if self._is_constant() and (isinstance(other, int | float) or (isinstance(other, ArrayType) and other._is_constant())):
            return None  # Constants are evaluated at trace time
        a = self._get_array()
        if isinstance(other, ArrayType):
            b = other._get_array()
            if a is None and b is None:
                return None
            if a is None:
                a = self._get_array(force=True)
            if b is None:
                b = other._get_array(force=True)
            if a is None or b is None:
                return None
            return type(self)._from_array(_op_result(a._binary_op(op, b, reverse), op))
        if a is None or isinstance(other, bool) or not isinstance(other, value | int | float) or \
           (isinstance(other, value) and other.dtype == 'bool'):
            return None
        if not reverse and isinstance(other, int | float) and \
           ((op in ('add', 'sub') and other == 0) or (op == 'mul' and other == 1)):
            return self
        return type(self)._from_array(_op_result(a._binary_op(op, other, reverse), op))

    def _elementwise(self, other: Any, op: BinOp, array_op: str,
                     reverse: bool = False) -> Any:
        """Element-wise operation with an instance, a sequence or a scalar,
        by array stencils if applicable.

        Arguments:
            other: Second operand
            op: Element-wise operation, called with an element of self as
                first and an element of other as second argument
            array_op: Name of the equivalent array stencil operation
            reverse: The array operation computes other (op) self

        Returns:
            The result, NotImplemented if the type of other implements
            the reflected operation
        """
        operand = self._elementwise_operand(other)
        if operand is NotImplemented:
            return NotImplemented
        ret = self._try_array_op(operand, array_op, reverse)
        if ret is not None:
            return ret
        return self._map_elements(operand, op)

    def _elementwise_operand(self, other: Any) -> Any:
        """Second operand of _elementwise converted for _map_elements,
        NotImplemented if the type of other implements the reflected operation"""
        return NotImplemented

    def _map_elements(self, other: Any, op: BinOp) -> 'ArrayType[Any]':
        """Element-wise operation without array stencils, other is
        converted by _elementwise_operand"""
        raise NotImplementedError(f"Element-wise operations are not supported for {type(self).__name__}")


def _op_result(arr: array[Any], op: str) -> array[Any]:
    """Result of an array operation of a vector or tensor: like for the
    scalar operations comparisons are bool"""
    return array._from_net(arr.net, arr.shape, 'bool') if op in COMPARISONS else arr

ArrayLike: TypeAlias = array[Any] | ArrayType[Any] | Sequence[Any]
"""Anything that can be converted to an array: an array, vector, tensor
or a (nested) sequence of numbers or copapy values"""

ArrayLike1D: TypeAlias = array[Any] | ArrayType[Any] | Sequence[float | value[Any]]
"""Like ArrayLike, but a plain sequence must be flat (one dimension)"""
