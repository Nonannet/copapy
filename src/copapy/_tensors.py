import math
from . import value
import copapy as cp
from ._arrays import array, ArrayType, IndexLike, NestedSequence, broadcast_shapes, _flatten, _contiguous_strides
from ._vectors import vector, VecFloatLike, VecIntLike, VecNumLike
from ._mixed import mixed_sum
from typing import Any, overload, TypeAlias, Callable, Iterator, Sequence, Iterable, Literal, TypeGuard
from ._helper_types import TNum, BinOp, U
from ._basic_types import uni, unifloat, uniint, AnyNumLike

TensorNumLike: TypeAlias = 'tensor[Any] | VecNumLike'
"""A tensor, vector, number or copapy value of any type"""

TensorIntLike: TypeAlias = 'tensor[int] | VecIntLike'
"""An int tensor, int vector, int number or copapy value of type int"""

TensorFloatLike: TypeAlias = 'tensor[float] | VecFloatLike'
"""A float tensor, float vector, float number or copapy value of type float"""


def _flat_indices(ranges: Sequence[range], strides: Sequence[int], offset: int = 0) -> list[int]:
    """Flat indices offset + sum(index * stride) for all combinations of the
    indices of the ranges, in row-major order (last range varies fastest)"""
    indices = [offset]
    for rng, stride in zip(ranges, strides):
        indices = [i + k * stride for i in indices for k in rng]
    return indices


def _static_keys(keys: 'Sequence[IndexLike]') -> 'TypeGuard[Sequence[int | slice]]':
    """True if no index is a runtime value"""
    return not any(isinstance(k, value) for k in keys)


class tensor(ArrayType[TNum]):
    """Generalized n-dimensional tensor class supporting numpy-style operations.

    A tensor can have any number of dimensions and supports element-wise operations,
    reshaping, transposition, and various reduction operations.
    """

    pack_threshold: int | None = 64

    def __init__(self, values: 'uni[TNum] | vector[TNum] | tensor[TNum] | array[TNum] | NestedSequence[TNum] | Iterable[uni[TNum]]',
                 shape: Sequence[int] | None = None, packed: bool | None = None):
        """Create a tensor with given values.

        Arguments:
            values: Nested sequence of constant values or copapy values,
                    a flat 1D iterable if shape is provided or an array (its
                    memory is used by the tensor without copying).
            shape: Optional shape of the tensor. If not provided, inferred from values.
            packed: True to always use array stencils for this tensor, False to never
                use them, None to decide by tensor.pack_threshold.
        """
        flat_values: tuple[Any, ...]
        if isinstance(values, array):
            self._init_from_array(values if shape is None else values.reshape(*shape), packed)
            return
        if shape is not None:
            flat_list: list[Any] = []
            assert isinstance(values, Iterable), "Values must be a sequence of scalars if shape is provided"
            for v in values:
                if isinstance(v, tensor) and v.ndim == 0:
                    v = v.values[0]  # 0-d tensors are unwrapped to their scalar value
                if not isinstance(v, (value, int, float)):
                    raise ValueError("Values must be a sequence of scalars if shape is provided")
                flat_list.append(v)
            flat_values = tuple(flat_list)
            new_shape: tuple[int, ...] = tuple(shape)
            if len(flat_values) != math.prod(new_shape):
                raise ValueError(f"Number of values ({len(flat_values)}) does not match shape {new_shape}")
        elif isinstance(values, (int, float, value)):
            # Scalar case: 0-dimensional tensor
            flat_values, new_shape = (values,), ()
        elif isinstance(values, vector):
            # 1D case from vector
            flat_values, new_shape = values.values, (len(values),)
        elif isinstance(values, tensor):
            # Copy constructor
            self._copy_elements(values, packed)
            return
        else:
            # General n-dimensional case
            assert isinstance(values, Sequence), "Values must be a sequence if shape is not provided"
            flat_list, new_shape = _flatten(values)
            flat_values = tuple(flat_list)

        self._set_elements(flat_values, new_shape, packed)

    def _get_flat_index(self, indices: Sequence[int]) -> int:
        """Convert multi-dimensional indices to flat index."""
        if len(indices) != len(self.shape):
            raise IndexError(f"Expected {len(self.shape)} indices, got {len(indices)}")

        flat_idx = 0
        stride = 1
        for i in range(len(self.shape) - 1, -1, -1):
            if not (0 <= indices[i] < self.shape[i]):
                raise IndexError(f"Index {indices[i]} out of bounds for dimension {i} with size {self.shape[i]}")
            flat_idx += indices[i] * stride
            stride *= self.shape[i]
        return flat_idx

    def __repr__(self) -> str:
        return f"tensor(shape={self.shape}, values={self.values if self.ndim == 0 else '...'})"

    def __len__(self) -> int:
        """Return the size of the first dimension."""
        if self.ndim == 0:
            raise TypeError("len() of a 0-d tensor")
        return self.shape[0]

    def get_scalar(self: 'tensor[TNum]', *key: int) -> uni[TNum]:
        """Get a single scalar value from the tensor given multi-dimensional indices.

        Arguments:
            *key: Variable number of indices for each dimension.

        Returns:
            The scalar value at the specified indices.
        """
        assert len(key) == self.ndim, f"Expected {self.ndim} indices, got {len(key)}"
        flat_idx = self._get_flat_index(key)
        return self.values[flat_idx]

    def item(self: 'tensor[TNum]') -> uni[TNum]:
        """The element of a tensor with one element, e.g. the scalar of the
        0-d result of 1D @ 1D."""
        if self.size() != 1:
            raise ValueError(f"item() requires a tensor with one element, not shape {self.shape}")
        return self.values[0]

    def __getitem__(self, key: 'IndexLike | Sequence[IndexLike]') -> 'tensor[TNum]':
        """Get a sub-tensor or element.

        Arguments:
            key: Integer index (returns tensor of rank n-1),
                 slice object (returns tensor with same rank),
                 tuple of indices/slices (returns sub-tensor or element),
                 or tuple of indices (returns single element).

        Returns:
            Sub-tensor or element value.
        """
        if self.ndim == 0:
            raise TypeError("Cannot index a 0-d tensor")

        if not _static_keys(key if isinstance(key, Sequence) else (key,)):
            ret = self._force_array()[key]
            if isinstance(ret, value):
                return tensor(ret)
            packed: tensor[TNum] = tensor._from_array(ret)
            return packed

        # Sub-tensors of a packed tensor by a strided copy, single elements from the values
        arr = self._view_array()
        if arr is not None:
            keys = key if isinstance(key, Sequence) else (key,)
            if not (len(keys) == self.ndim and all(isinstance(k, int) for k in keys)):
                sub = arr[key]
                assert isinstance(sub, array)  # Not all dimensions indexed
                return tensor._from_array(sub)

        # Handle single slice
        if isinstance(key, slice):
            return self._handle_slice((key,))

        # Handle tuple of indices/slices
        if isinstance(key, Sequence) and _static_keys(key):
            return self._handle_slice(key)

        # Handle single integer index
        assert isinstance(key, int), f"indices must be integers, slices, or tuples thereof, not {type(key)}"
        # Return a sub-tensor of rank n-1
        if not (-self.shape[0] <= key < self.shape[0]):
            raise IndexError(f"Index {key} out of bounds for dimension 0 with size {self.shape[0]}")

        if key < 0:
            key += self.shape[0]

        # Calculate which elements belong to this slice
        sub_shape = self.shape[1:]
        sub_size = math.prod(sub_shape)

        start_idx = key * sub_size
        end_idx = start_idx + sub_size

        sub_values = self.values[start_idx:end_idx]

        if not sub_shape:
            #assert False, (sub_shape, len(sub_shape), sub_values[0])
            return tensor(sub_values[0])

        return tensor(sub_values, sub_shape)

    def _handle_slice(self, keys: Sequence[int | slice]) -> 'tensor[TNum]':
        """Handle slicing operations on the tensor."""
        strides = _contiguous_strides(self.shape)
        offset = 0
        ranges: list[range] = []  # Dimensions of the result (sliced or not indexed)
        range_strides: list[int] = []

        for i, key in enumerate(keys):
            if i >= self.ndim:
                raise IndexError(f"Too many indices for tensor of rank {self.ndim}")

            dim_size = self.shape[i]

            if isinstance(key, int):
                if not (-dim_size <= key < dim_size):
                    raise IndexError(f"Index {key} out of bounds for dimension {i} with size {dim_size}")
                if key < 0:
                    key += dim_size
                offset += key * strides[i]
            else:
                assert isinstance(key, slice), f"indices must be integers or slices, not {type(key)}"
                ranges.append(range(*key.indices(dim_size)))
                range_strides.append(strides[i])

        # Remaining dimensions (full ranges)
        ranges += [range(d) for d in self.shape[len(keys):]]
        range_strides += strides[len(keys):]

        selected_values = [self.values[i] for i in _flat_indices(ranges, range_strides, offset)]
        if not ranges:
            # Single element (all were integers)
            return tensor(selected_values[0])
        return tensor(tuple(selected_values), tuple(len(r) for r in ranges))

    def __iter__(self) -> Iterator['tensor[TNum]']:
        """Iterate over the first dimension."""
        if self.ndim == 0:
            raise TypeError("Cannot iterate over a 0-d tensor")

        for i in range(self.shape[0]):
            yield self[i]

    @overload
    def __add__(self: 'tensor[int]', other: TensorIntLike) -> 'tensor[int]': ...
    @overload
    def __add__(self: 'tensor[int]', other: TensorFloatLike) -> 'tensor[float]': ...
    @overload
    def __add__(self: 'tensor[float]', other: TensorNumLike) -> 'tensor[float]': ...
    @overload
    def __add__(self, other: TensorNumLike) -> 'tensor[Any]': ...
    def __add__(self, other: TensorNumLike) -> Any:
        """Element-wise addition."""
        return self._elementwise(other, lambda a, b: a + b, 'add')

    @overload
    def __radd__(self: 'tensor[int]', other: VecIntLike) -> 'tensor[int]': ...
    @overload
    def __radd__(self: 'tensor[int]', other: VecFloatLike) -> 'tensor[float]': ...
    @overload
    def __radd__(self: 'tensor[float]', other: VecNumLike) -> 'tensor[float]': ...
    @overload
    def __radd__(self, other: VecNumLike) -> 'tensor[Any]': ...
    def __radd__(self, other: Any) -> Any:
        return self + other

    @overload
    def __sub__(self: 'tensor[int]', other: TensorIntLike) -> 'tensor[int]': ...
    @overload
    def __sub__(self: 'tensor[int]', other: TensorFloatLike) -> 'tensor[float]': ...
    @overload
    def __sub__(self: 'tensor[float]', other: TensorNumLike) -> 'tensor[float]': ...
    @overload
    def __sub__(self, other: TensorNumLike) -> 'tensor[Any]': ...
    def __sub__(self, other: TensorNumLike) -> Any:
        """Element-wise subtraction."""
        return self._elementwise(other, lambda a, b: a - b, 'sub')

    @overload
    def __rsub__(self: 'tensor[int]', other: VecIntLike) -> 'tensor[int]': ...
    @overload
    def __rsub__(self: 'tensor[int]', other: VecFloatLike) -> 'tensor[float]': ...
    @overload
    def __rsub__(self: 'tensor[float]', other: VecNumLike) -> 'tensor[float]': ...
    @overload
    def __rsub__(self, other: VecNumLike) -> 'tensor[Any]': ...
    def __rsub__(self, other: TensorNumLike) -> Any:
        return self._elementwise(other, lambda a, b: b - a, 'sub', reverse=True)

    @overload
    def __mul__(self: 'tensor[int]', other: TensorIntLike) -> 'tensor[int]': ...
    @overload
    def __mul__(self: 'tensor[int]', other: TensorFloatLike) -> 'tensor[float]': ...
    @overload
    def __mul__(self: 'tensor[float]', other: TensorNumLike) -> 'tensor[float]': ...
    @overload
    def __mul__(self, other: TensorNumLike) -> 'tensor[Any]': ...
    def __mul__(self, other: TensorNumLike) -> Any:
        """Element-wise multiplication."""
        return self._elementwise(other, lambda a, b: a * b, 'mul')

    @overload
    def __rmul__(self: 'tensor[int]', other: VecIntLike) -> 'tensor[int]': ...
    @overload
    def __rmul__(self: 'tensor[int]', other: VecFloatLike) -> 'tensor[float]': ...
    @overload
    def __rmul__(self: 'tensor[float]', other: VecNumLike) -> 'tensor[float]': ...
    @overload
    def __rmul__(self, other: VecNumLike) -> 'tensor[Any]': ...
    def __rmul__(self, other: TensorNumLike) -> Any:
        return self * other

    def __truediv__(self, other: TensorNumLike) -> 'tensor[float]':
        """Element-wise division."""
        return self._elementwise(other, lambda a, b: a / b, 'div')

    def __rtruediv__(self, other: TensorNumLike) -> 'tensor[float]':
        """Element-wise right division."""
        return self._elementwise(other, lambda a, b: b / a, 'div', reverse=True)

    @overload
    def __pow__(self: 'tensor[int]', other: TensorIntLike) -> 'tensor[int]': ...
    @overload
    def __pow__(self: 'tensor[int]', other: TensorFloatLike) -> 'tensor[float]': ...
    @overload
    def __pow__(self: 'tensor[float]', other: TensorNumLike) -> 'tensor[float]': ...
    @overload
    def __pow__(self, other: TensorNumLike) -> 'tensor[Any]': ...
    def __pow__(self, other: TensorNumLike) -> Any:
        """Element-wise power."""
        if isinstance(other, int) and not isinstance(other, bool) and 1 <= other < 8:
            ret: tensor[Any] = self
            for _ in range(other - 1):
                ret = ret * self
            return ret
        return self._elementwise(other, lambda a, b: a ** b, 'pow')

    @overload
    def __rpow__(self: 'tensor[int]', other: VecIntLike) -> 'tensor[int]': ...
    @overload
    def __rpow__(self: 'tensor[int]', other: VecFloatLike) -> 'tensor[float]': ...
    @overload
    def __rpow__(self: 'tensor[float]', other: VecNumLike) -> 'tensor[float]': ...
    @overload
    def __rpow__(self, other: VecNumLike) -> 'tensor[Any]': ...
    def __rpow__(self, other: TensorNumLike) -> Any:
        return self._elementwise(other, lambda a, b: b ** a, 'pow', reverse=True)

    def __gt__(self, other: TensorNumLike) -> 'tensor[int]':
        """Element-wise greater than."""
        return self._elementwise(other, lambda a, b: a > b, 'gt')

    def __lt__(self, other: TensorNumLike) -> 'tensor[int]':
        """Element-wise less than."""
        return self._elementwise(other, lambda a, b: a < b, 'gt', reverse=True)

    def __ge__(self, other: TensorNumLike) -> 'tensor[int]':
        """Element-wise greater than or equal."""
        return self._elementwise(other, lambda a, b: a >= b, 'ge')

    def __le__(self, other: TensorNumLike) -> 'tensor[int]':
        """Element-wise less than or equal."""
        return self._elementwise(other, lambda a, b: a <= b, 'ge', reverse=True)

    def __eq__(self, other: TensorNumLike) -> 'tensor[int]':  # type: ignore
        """Element-wise equality."""
        return self._elementwise(other, lambda a, b: a == b, 'eq')

    def __ne__(self, other: TensorNumLike) -> 'tensor[int]':  # type: ignore
        """Element-wise inequality."""
        return self._elementwise(other, lambda a, b: a != b, 'ne')

    def _elementwise(self, other: Any, op: BinOp, array_op: str,
                     reverse: bool = False) -> 'tensor[Any]':
        ret: tensor[Any] = super()._elementwise(other, op, array_op, reverse)
        return ret

    def _elementwise_operand(self, other: Any) -> Any:
        if isinstance(other, cp.cxvalue | cp.cxtensor | cp.fixed64):
            return NotImplemented  # These implement the reflected operation
        if isinstance(other, Sequence | vector):
            return tensor(other)
        return other

    def _map_elements(self, other: Any, op: BinOp) -> 'tensor[Any]':
        """Element-wise operation with broadcasting support"""
        if isinstance(other, tensor):
            self_shape = self.shape
            other_shape = other.shape

            # Check if shapes are identical
            if self_shape == other_shape:
                result_vals = tuple(op(a, b) for a, b in zip(self.values, other.values))
                return tensor(result_vals, self_shape)

            # Broadcast shapes using numpy-style broadcasting rules
            result_shape = broadcast_shapes(self_shape, other_shape)

            # Expand both tensors to the broadcast shape
            self_expanded = self._expand_to_shape(result_shape)
            other_expanded = other._expand_to_shape(result_shape)

            # Apply operation element-wise
            result_vals = tuple(op(a, b) for a, b in zip(self_expanded.values, other_expanded.values))
            return tensor(result_vals, result_shape)

        else:
            # Broadcast scalar
            result_vals = tuple(op(v, other) for v in self.values)
            return tensor(result_vals, self.shape)

    def _expand_to_shape(self, target_shape: tuple[int, ...]) -> 'tensor[TNum]':
        """Expand tensor to target shape using broadcasting (repeating dimensions of size 1).
        """
        if self.shape == target_shape:
            return self

        # Pad self.shape with 1s on the left to match target_shape length
        missing = len(target_shape) - len(self.shape)
        padded_self_shape = (1,) * missing + self.shape

        # Validate broadcasting is possible
        for s, t in zip(padded_self_shape, target_shape):
            if s != t and s != 1:
                raise ValueError(f"Cannot broadcast shape {self.shape} to {target_shape}")

        # Repeated dimensions have stride 0
        strides = [0 if s == 1 else st for s, st in
                   zip(padded_self_shape, (0,) * missing + _contiguous_strides(self.shape))]
        indices = _flat_indices([range(t) for t in target_shape], strides)
        # Without repetition the result is only reshaped and keeps the packing mode
        packed = self._packed if len(indices) == self.size() else None
        return tensor(tuple(self.values[i] for i in indices), target_shape, packed=packed)

    def reshape(self, *new_shape: int) -> 'tensor[TNum]':
        """Reshape the tensor to a new shape.

        Arguments:
            *new_shape: New shape dimensions. Use -1 for one dimension to infer automatically.

        Returns:
            A new tensor with the specified shape.
        """
        shape_arg: tuple[int, ...] | int = new_shape if len(new_shape) != 1 else new_shape[0]
        if isinstance(shape_arg, int):
            new_shape = (shape_arg,)
        else:
            new_shape = shape_arg

        # Handle -1 in shape (automatic dimension inference)
        neg_one_count = sum(1 for d in new_shape if d == -1)
        if neg_one_count > 1:
            raise ValueError("Only one dimension can be -1")

        if neg_one_count == 1:
            known_size = math.prod(d for d in new_shape if d != -1)

            if self.size() % known_size != 0:
                raise ValueError(f"Cannot infer dimension from size {self.size()} with shape {new_shape}")

            inferred_dim = self.size() // known_size
            new_shape = tuple(inferred_dim if d == -1 else d for d in new_shape)

        if math.prod(new_shape) != self.size():
            raise ValueError(f"Cannot reshape tensor of size {self.size()} into shape {new_shape}")

        if self._array is not None and self._packed is not False:
            # Same memory, same element order
            ret: tensor[Any] = tensor._from_array(self._array.reshape(*new_shape), self._packed)
            ret._values = self._values
            ret._element_refs = self._element_refs
            return ret
        return tensor(self.values, new_shape, packed=self._packed)

    @overload
    def trace(self: 'tensor[TNum]') -> uni[TNum]: ...
    @overload
    def trace(self: 'tensor[int]') -> uniint: ...
    @overload
    def trace(self: 'tensor[float]') -> unifloat: ...
    def trace(self) -> Any:
        """Calculate the trace (sum of diagonal elements).

        Returns:
            The sum of diagonal elements.
        """
        assert self.ndim == 2 and self.shape[0] == self.shape[1], "Trace is only defined for square matrices"
        return mixed_sum(self.get_scalar(i, i) for i in range(self.shape[0]))

    def transpose(self, *axes: int) -> 'tensor[TNum]':
        """Transpose the tensor.

        Arguments:
            *axes: Permutation of axes. If not provided, reverses all axes.

        Returns:
            A transposed tensor.
        """
        if not axes:
            axes = tuple(range(self.ndim - 1, -1, -1))

        if len(axes) != self.ndim:
            raise ValueError("axes don't match tensor")

        if any(not (0 <= ax < self.ndim) for ax in axes):
            raise ValueError(f"Invalid axes for tensor of rank {self.ndim}")

        if len(set(axes)) != len(axes):
            raise ValueError(f"Repeated axis in transpose: {axes}")

        arr = self._view_array()
        if arr is not None:
            return tensor._from_array(arr.transpose(*axes))

        new_shape = tuple(self.shape[ax] for ax in axes)
        strides = _contiguous_strides(self.shape)
        indices = _flat_indices([range(d) for d in new_shape], [strides[ax] for ax in axes])
        return tensor([self.values[i] for i in indices], new_shape)

    def flatten(self) -> 'tensor[TNum]':
        """Flatten the tensor to 1D.

        Returns:
            A flattened 1D tensor.
        """
        return self.reshape(-1)

    def _matmul(self, other: 'RealTensorLike') -> 'AnyNumLike | tensor[Any]':
        if self.ndim < 1 or other.ndim < 1:
            raise ValueError("matmul requires tensors with at least 1 dimension")

        other_t = tensor(other) if isinstance(other, vector) else other
        if self.ndim <= 2 and other.ndim <= 2 and not (self._is_constant() and other_t._is_constant()):
            a, b = self._get_array(), other_t._get_array()
            if a is not None or b is not None:
                a = a if a is not None else self._get_array(force=True)
                b = b if b is not None else other_t._get_array(force=True)
                if a is not None and b is not None:
                    ret = a @ b
                    if isinstance(ret, value):
                        return ret
                    packed_result: tensor[Any] = tensor._from_array(ret)
                    return packed_result

        # For 1D x 1D: dot product (returns scalar)
        if self.ndim == 1 and other.ndim == 1:
            if self.shape[0] != other.shape[0]:
                raise ValueError(f"Shape mismatch: ({self.shape[0]},) @ ({other.shape[0]},)")
            result: AnyNumLike = mixed_sum(a * b for a, b in zip(self.values, other.values))
            return result

        # For 2D x 2D: standard matrix multiplication
        if self.ndim == 2 and other.ndim == 2 and isinstance(other, tensor):
            if self.shape[1] != other.shape[0]:
                raise ValueError(f"Shape mismatch: {self.shape} @ {other.shape}")

            a_vals, b_vals = self.values, other.values
            rows, inner, cols = self.shape[0], self.shape[1], other.shape[1]
            result_values = [mixed_sum(a_vals[i * inner + k] * b_vals[k * cols + j] for k in range(inner))
                             for i in range(rows) for j in range(cols)]

            return tensor(tuple(result_values), (rows, cols))

        # For 1D x 2D: treat 1D as row vector
        if self.ndim == 1 and other.ndim == 2 and isinstance(other, tensor):
            if self.shape[0] != other.shape[0]:
                raise ValueError(f"Shape mismatch: ({self.shape[0]},) @ {other.shape}")

            a_vals, b_vals = self.values, other.values
            cols = other.shape[1]
            result_values = [mixed_sum(a_vals[k] * b_vals[k * cols + j] for k in range(self.shape[0]))
                             for j in range(cols)]

            return tensor(tuple(result_values), (cols,))

        # For 2D x 1D: treat 1D as column vector
        if self.ndim == 2 and other.ndim == 1:
            if self.shape[1] != other.shape[0]:
                raise ValueError(f"Shape mismatch: {self.shape} @ ({other.shape[0]},)")

            a_vals, b_vals = self.values, other.values
            inner = self.shape[1]
            result_values = [mixed_sum(a_vals[i * inner + k] * b_vals[k] for k in range(inner))
                             for i in range(self.shape[0])]

            return tensor(tuple(result_values), (self.shape[0],))

        raise NotImplementedError(f"matmul not implemented for shapes {self.ndim}D @ {other.ndim}D")

    @overload
    def __matmul__(self: 'tensor[int]', other: 'vector[int]') -> 'vector[int]': ...
    @overload
    def __matmul__(self, other: 'vector[float]') -> 'vector[float]': ...
    @overload
    def __matmul__(self: 'tensor[float]', other: 'vector[int] | vector[float]') -> 'vector[float]': ...
    @overload
    def __matmul__(self: 'tensor[int]', other: 'tensor[int]') -> 'tensor[int]': ...
    @overload
    def __matmul__(self, other: 'tensor[float]') -> 'tensor[float]': ...
    @overload
    def __matmul__(self: 'tensor[float]', other: 'tensor[int] | tensor[float]') -> 'tensor[float]': ...
    def __matmul__(self, other: 'RealTensorLike') -> Any:
        """Matrix multiplication. With a vector as other,
        the tensor must be 2D and the result is a vector.

        Arguments:
            other: Another tensor or a vector to multiply with.

        Returns:
            Result of matrix multiplication.

        Raises:
            ValueError: If shapes are incompatible for matrix multiplication.
        """
        if isinstance(other, vector):
            if self.ndim != 2:
                raise ValueError(f"tensor @ vector requires a 2D tensor, not {self.ndim}D (use dot for 1D)")
            ret = self._matmul(other)
            assert isinstance(ret, tensor)  # 2D @ 1D is no scalar
            return _to_vector(ret)
        if not isinstance(other, tensor):
            return NotImplemented
        ret = self._matmul(other)
        return ret if isinstance(ret, tensor) else tensor(ret)

    @overload
    def sum(self, axis: None = None, keepdims: Literal[False] = False) -> uni[TNum]: ...
    @overload
    def sum(self, axis: None = None, *, keepdims: Literal[True]) -> 'tensor[TNum]': ...
    @overload
    def sum(self, axis: int | Sequence[int], keepdims: bool = False) -> 'tensor[TNum]': ...
    @overload
    def sum(self, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> 'uni[TNum] | tensor[TNum]': ...
    def sum(self, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Any:
        """Sum all or along specified axis/axes. The type of the result does
        not depend on the shape: a scalar for axis None without keepdims, else
        a tensor (0-d if all axes are summed, use item() for the scalar).

        Arguments:
            axis: Axis or tuple of axes along which to sum. If None, sums all elements.
            keepdims: If True, keep reduced dimensions as size 1.

        Returns:
            Scalar or tensor with reduced dimension(s).
        """
        if axis is None:
            arr = None if self._is_constant() else self._get_array()
            result = arr.sum() if arr is not None else mixed_sum(self.values)
            if keepdims:
                # Return tensor with all dimensions set to 1
                new_shape = [1 for _ in self.shape]
                return tensor((result,), new_shape)
            return result

        # Handle single axis (convert to tuple for uniform processing)
        if isinstance(axis, int):
            axes: tuple[int, ...] = (axis,)
        else:
            axes = tuple(axis)

        # Validate and normalize axes
        normalized_axes: list[int] = []
        for ax in axes:
            if not (-self.ndim <= ax < self.ndim):
                raise ValueError(f"Axis {ax} is out of bounds for tensor of rank {self.ndim}")
            if ax < 0:
                ax += self.ndim
            if ax not in normalized_axes:
                normalized_axes.append(ax)

        # Sort axes in descending order for easier dimension removal
        normalized_axes = sorted(set(normalized_axes), reverse=True)

        arr = None if self._is_constant() else self._get_array()
        if arr is not None:
            total = arr.sum(normalized_axes, keepdims)
            return tensor._from_array(total) if isinstance(total, array) else tensor(total)

        # Sum along specified axes
        new_shape = list(self.shape)
        for ax in normalized_axes:
            new_shape.pop(ax)

        if not new_shape:
            # All axes summed
            return tensor([mixed_sum(self.values)], (1,) * self.ndim if keepdims else ())

        new_size = math.prod(new_shape)

        # Index of each element in the result: summed axes have stride 0
        kept_strides = iter(_contiguous_strides(new_shape))
        strides = [0 if ax in normalized_axes else next(kept_strides) for ax in range(self.ndim)]
        targets = _flat_indices([range(d) for d in self.shape], strides)

        # Elements are added in the order of the flat index
        new_values: list[uni[TNum]] = [self.values[0]] * new_size
        new_v_mask: list[bool] = [False] * new_size
        for v, new_flat_idx in zip(self.values, targets):
            if new_v_mask[new_flat_idx]:
                new_values[new_flat_idx] = new_values[new_flat_idx] + v
            else:
                new_values[new_flat_idx] = v
                new_v_mask[new_flat_idx] = True

        if keepdims:
            # Restore reduced dimensions as size 1
            full_shape = list(self.shape)
            for ax in normalized_axes:
                full_shape[ax] = 1
            return tensor(new_values, tuple(full_shape))

        return tensor(new_values, tuple(new_shape))

    @overload
    def mean(self, axis: None = None, keepdims: Literal[False] = False) -> unifloat: ...
    @overload
    def mean(self, axis: None = None, *, keepdims: Literal[True]) -> 'tensor[float]': ...
    @overload
    def mean(self, axis: int | Sequence[int], keepdims: bool = False) -> 'tensor[float]': ...
    @overload
    def mean(self, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> 'unifloat | tensor[float]': ...
    def mean(self, axis: int | Sequence[int] | None = None, keepdims: bool = False) -> Any:
        """Calculate mean of all elements or along specified axis/axes.

        Arguments:
            axis: Axis or tuple of axes along which to compute mean. If None, computes overall mean.
            keepdims: If True, keep reduced dimensions as size 1.

        Returns:
            Scalar or tensor with reduced dimension(s).
        """
        total: Any = self.sum(axis, keepdims)
        # Number of elements averaged into each element of the result
        count = self.size() // (total.size() if isinstance(total, tensor) else 1)
        return total / count

    def map(self, func: Callable[[Any], uni[U]]) -> 'tensor[U]':
        """Apply a function to each element.

        Arguments:
            func: Function to apply to each element.

        Returns:
            A new tensor with the function applied element-wise.
        """
        result_vals = tuple(func(v) for v in self.values)
        return tensor(result_vals, self.shape)

    @property
    def T(self) -> 'tensor[TNum]':
        """Transpose all axes (equivalent to transpose() with no args)."""
        return self.transpose()


RealTensorLike: TypeAlias = tensor[Any] | vector[Any]
"""Tensor or vector of real numbers"""


def _to_vector(t: tensor[TNum]) -> vector[TNum]:
    """1D tensor as vector, a packed tensor keeps its array"""
    assert t.ndim == 1, f"Can not convert a tensor of shape {t.shape} to a vector"
    if t._array is not None:
        return vector._from_array(t._array, t._packed)
    return vector(t.values, t._packed)


@overload
def matmul(a: 'cp.cxtensor', b: 'cp.cxtensor | RealTensorLike') -> 'cp.cxtensor': ...
@overload
def matmul(a: RealTensorLike, b: 'cp.cxtensor') -> 'cp.cxtensor': ...
@overload
def matmul(a: tensor[int], b: vector[int]) -> vector[int]: ...
@overload
def matmul(a: tensor[Any], b: vector[Any]) -> vector[float]: ...
@overload
def matmul(a: vector[int], b: tensor[int]) -> vector[int]: ...
@overload
def matmul(a: vector[Any], b: tensor[Any]) -> vector[float]: ...
@overload
def matmul(a: tensor[int], b: tensor[int]) -> tensor[int]: ...
@overload
def matmul(a: tensor[Any], b: tensor[Any]) -> tensor[float]: ...
@overload
def matmul(a: vector[int], b: vector[int]) -> uniint: ...
@overload
def matmul(a: vector[Any], b: vector[Any]) -> unifloat: ...
@overload
def matmul(a: array[int], b: array[int]) -> value[int] | array[int]: ...
@overload
def matmul(a: array[Any], b: array[Any]) -> value[float] | array[float]: ...
def matmul(a: Any, b: Any) -> Any:
    """Matrix product a @ b for 1D and 2D operands.

    For tensors the result is a tensor (0-d for 1D @ 1D, a 2D
    tensor and a vector give a vector, two vectors their dot
    product. With a cxtensor operand the result is a cxtensor.

    Arguments:
        a: Left operand
        b: Right operand

    Returns:
        The matrix product

    Raises:
        TypeError: For operand types that are not supported
        ValueError: If shapes are incompatible for matrix multiplication
    """
    return a @ b


def zeros(shape: Sequence[int] | int) -> tensor[int]:
    """Create a zero tensor of given shape.

    Arguments:
        shape: shape of the tensor to create.

    Returns:
        New tensor of given shape, initialized with zeros."""
    if isinstance(shape, int):
        shape = (shape,)

    return tensor([0] * math.prod(shape), tuple(shape))


def ones(shape: Sequence[int] | int) -> tensor[int]:
    """Create a tensor of ones with given shape.

    Arguments:
        shape: shape of the tensor to create.

    Returns:
        New tensor of given shape, initialized with ones."""
    if isinstance(shape, int):
        shape = (shape,)

    return tensor([1] * math.prod(shape), tuple(shape))


@overload
def concat(tensors: Sequence[vector[U]]) -> vector[U]: ...
@overload
def concat(tensors: Sequence[tensor[U]], axis: int = 0) -> tensor[U]: ...
@overload
def concat(tensors: 'Sequence[cp.fixed64]', axis: int = 0) -> 'cp.fixed64': ...
def concat(tensors: Sequence[Any], axis: int = 0) -> Any:
    """Concatenate tensors, vectors or fixed64 arrays along a specified axis.

    Arguments:
        tensors: Tensors, vectors or fixed64 arrays to concatenate. Must have the same shape except for
            the specified axis. With a fixed64 the other arrays are converted to fixed64.
        axis: Axis along which to concatenate (default 0).

    Returns:
        A new tensor, vector or fixed64 resulting from concatenation.
    """
    assert tensors, "At least one tensor must be provided"
    if any(isinstance(item, cp.fixed64) for item in tensors):
        return cp.fixed64._concat(tensors, axis)

    # Check if all inputs are vectors
    all_vectors = all(isinstance(item, vector) for item in tensors)

    # Convert vectors to tensors for uniform processing
    tensor_list: list[tensor[Any]] = []
    for item in tensors:
        if isinstance(item, vector):
            tensor_list.append(tensor(item.values, item.shape))
        else:
            tensor_list.append(item)

    first_shape = tensor_list[0].shape
    ndim = len(first_shape)

    if axis < 0:
        axis += ndim

    assert 0 <= axis < ndim

    # Shape checks
    for t in tensor_list:
        assert len(t.shape) == ndim
        for i in range(ndim):
            if i != axis:
                assert t.shape[i] == first_shape[i]

    # Output shape
    new_shape = list(first_shape)
    new_shape[axis] = sum(t.shape[axis] for t in tensor_list)

    # Compute block sizes
    inner_block = math.prod(first_shape[axis + 1:])
    outer_block = math.prod(first_shape[:axis])

    new_values: list[uni[Any]] = []

    for outer in range(outer_block):
        for t in tensor_list:
            axis_size = t.shape[axis]
            start = outer * axis_size * inner_block
            end = start + axis_size * inner_block
            new_values.extend(t.values[start:end])

    result_tensor = tensor(new_values, tuple(new_shape))

    # If all inputs were vectors and result is 1D, return as vector
    if all_vectors and result_tensor.ndim == 1:
        return vector(result_tensor.values)

    return result_tensor


@overload
def ravel(t: tensor[U]) -> tensor[U]: ...
@overload
def ravel(t: array[U]) -> array[U]: ...
def ravel(t: tensor[U] | array[U]) -> tensor[U] | array[U]:
    """Flatten a tensor or array to one dimension.

    Arguments:
        t: n-dimensional tensor or array.

    Returns:
        A 1D tensor or array containing all elements of the input.
    """
    return t.flatten()


@overload
def arange(start: int, stop: int | None = None, step: int = 1) -> tensor[int]: ...
@overload
def arange(start: float, stop: float | None = None, step: float = 1) -> tensor[float]: ...
def arange(start: int | float, stop: int | float | None = None,
           step: int | float = 1) -> tensor[Any]:
    """Create a tensor with evenly spaced values.

    Arguments:
        start: Start value (or stop if stop is None).
        stop: Stop value (exclusive).
        step: Step between values.

    Returns:
        A 1D tensor, of floats if any argument is a float.
    """
    if stop is None:
        stop = start
        start = 0
    if any(isinstance(a, float) for a in (start, stop, step)):
        start = float(start)

    # Determine type
    values_list: list[int | float] = []
    current = start
    if step > 0:
        while current < stop:
            values_list.append(current)
            current += step
    elif step < 0:
        while current > stop:
            values_list.append(current)
            current += step
    else:
        raise ValueError("step cannot be zero")

    return tensor(tuple(values_list), (len(values_list),))


def eye(rows: int, cols: int | None = None) -> tensor[int]:
    """Create an identity tensor with ones on diagonal.

    Arguments:
        rows: Number of rows.
        cols: Number of columns (defaults to rows).

    Returns:
        A 2D identity tensor.
    """
    if cols is None:
        cols = rows

    values_list: list[int] = []

    for i in range(rows):
        for j in range(cols):
            values_list.append(1 if i == j else 0)

    return tensor(tuple(values_list), (rows, cols))


def identity(size: int) -> tensor[int]:
    """Create a square identity tensor.

    Arguments:
        size: Size of the square tensor.

    Returns:
        A square 2D identity tensor.
    """
    return eye(size, size)


@overload
def diagonal(vec: tensor[int] | vector[int]) -> tensor[int]: ...
@overload
def diagonal(vec: tensor[float] | vector[float]) -> tensor[float]: ...
def diagonal(vec: RealTensorLike) -> tensor[Any]:
    """Create a diagonal tensor from a 1D tensor.

    Arguments:
        vec: A 1D tensor with values to place on the diagonal.

    Returns:
        A 2D tensor with the input values on the diagonal and zeros elsewhere.
    """
    if vec.ndim != 1:
        raise ValueError(f"Input must be 1D, got {vec.ndim}D")

    size = len(vec)
    values_list: list[Any] = []

    for i in range(size):
        for j in range(size):
            if i == j:
                values_list.append(vec.values[i])
            else:
                values_list.append(0)

    return tensor(tuple(values_list), (size, size))
