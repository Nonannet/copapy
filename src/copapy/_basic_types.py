import functools
import pkgutil
import struct
import weakref
from typing import Any, Sequence, TypeVar, overload, TypeAlias, Generic, Callable
from ._stencils import stencil_database, detect_process_arch
import copapy as cp
from ._helper_types import TNum

NumLike: TypeAlias = 'value[int] | value[float] | int | float'
"""An int or float number or a copapy value of type int or float"""

unifloat: TypeAlias = 'value[float] | float'
"""A float number or a copapy value of type float"""

uniint: TypeAlias = 'value[int] | int'
"""An int number or a copapy value of type int"""

AnyNumLike: TypeAlias = 'value[Any] | int | float'
"""An int or float number or a copapy value of any type (incl. bool)"""

stencil_cache: dict[tuple[str, str], stencil_database] = {}


TFunc = TypeVar("TFunc", bound=Callable[..., Any])


def scalar_op(func: TFunc) -> TFunc:
    """Decorator for binary operators of value: returns NotImplemented for
    non-scalar operands, so Python falls back to the reflected operator
    of the other operand (e.g. vector.__rsub__ for value - vector). With a
    Python complex number the operation is done by cxvalue (x + 2j)."""
    @functools.wraps(func)
    def wrapper(self: Any, other: Any) -> Any:
        if isinstance(other, complex):
            cx_op = getattr(cp.cxvalue, func.__name__, None)
            return NotImplemented if cx_op is None else cx_op(cp.cxvalue(self), other)
        if not isinstance(other, (value, int, float)):
            return NotImplemented
        return func(self, other)
    return wrapper  # type: ignore[return-value]


def stencil_db_from_package(arch: str = 'native', optimization: str = 'O3') -> stencil_database:
    global stencil_cache
    ci = (arch, optimization)
    if ci in stencil_cache:
        return stencil_cache[ci]  # return cached stencil db
    if arch == 'native':
        arch = detect_process_arch()
    stencil_data = pkgutil.get_data(__name__, f"obj/stencils_{arch}_{optimization}.o")
    assert stencil_data, f"stencils_{arch}_{optimization} not found"
    sdb = stencil_database(stencil_data)
    stencil_cache[ci] = sdb
    return sdb


generic_sdb = stencil_db_from_package()


def transl_type(t: str) -> str:
    return {'bool': 'int'}.get(t, t)


class Node:
    """A Node represents an computational operation like ADD or other operations
    like read and write from or to the memory or IOs. In the computation graph
    Nodes are connected via Nets.

    Attributes:
        args (list[Net]): The input Nets to this Node.
        name (str): The name of the operation this Node represents.
    """
    def __init__(self) -> None:
        self.args: tuple[Net, ...] = ()
        self.name: str = ''

    def __repr__(self) -> str:
        return f"Node:{self.name}({', '.join(str(a) for a in self.args) if self.args else (self.value if isinstance(self, HeadNode) else '')})"


class Net:
    """A Net represents a scalar type in the computation graph - or more generally it
    connects Nodes together.

    Attributes:
        dtype (str): The data type of this Net.
        source (Node): The Node that produces the value for this Net.
    """
    def __init__(self, dtype: str, source: Node):
        self.dtype = dtype
        self.source = source

    def __repr__(self) -> str:
        return f"h:{str(hash(self))[-5:]}"


class value(Generic[TNum]):
    """A "value" represents a typed scalar variable. It supports arithmetic and
    comparison operations.

    Attributes:
        dtype (str): Data type of this value.
    """
    def __init__(self, source: TNum | Net, dtype: str | None = None):
        """Instance a value.

        Arguments:
            dtype: Data type of this value.
            net: Reference to the underlying Net in the graph
        """
        if isinstance(source, Net):
            self.net: Net = source
            if dtype:
                assert transl_type(dtype) == source.dtype, f"Type of Net ({source.dtype}) does not match {dtype}"
                self.dtype: str = dtype
            else:
                self.dtype = source.dtype
        elif dtype == 'int' or dtype == 'bool':
            new_node = Input(int(source))
            self.net = Net(new_node.dtype, new_node)
            self.dtype = dtype
        elif dtype == 'float':
            new_node = Input(float(source))
            self.net = Net(new_node.dtype, new_node)
            self.dtype = dtype
        elif dtype is None:
            if isinstance(source, bool):
                new_node = Input(source)
                self.net = Net(new_node.dtype, new_node)
                self.dtype = 'bool'
            else:
                new_node = Input(source)
                self.net = Net(new_node.dtype, new_node)
                self.dtype = new_node.dtype
        else:
            raise ValueError(f'Unknown type: {dtype}')

    def __repr__(self) -> str:
        return f"h:{str(hash(self.net.source))[-5:]}"

    @overload
    def __add__(self: 'value[TNum]', other: 'uni[TNum]') -> 'value[TNum]': ...
    @overload
    def __add__(self: 'value[int]', other: uniint) -> 'value[int]': ...
    @overload
    def __add__(self, other: unifloat) -> 'value[float]': ...
    @overload
    def __add__(self: 'value[float]', other: NumLike) -> 'value[float]': ...
    @overload
    def __add__(self, other: AnyNumLike) -> 'value[float] | value[int]': ...
    @scalar_op
    def __add__(self, other: AnyNumLike) -> Any:
        if not isinstance(other, value) and other == 0:
            return self
        return add_op('add', [self, other], True)

    @overload
    def __radd__(self: 'value[TNum]', other: TNum) -> 'value[TNum]': ...
    @overload
    def __radd__(self: 'value[int]', other: int) -> 'value[int]': ...
    @overload
    def __radd__(self, other: float) -> 'value[float]': ...
    @scalar_op
    def __radd__(self, other: NumLike) -> Any:
        return self + other

    @overload
    def __sub__(self: 'value[TNum]', other: 'uni[TNum]') -> 'value[TNum]': ...
    @overload
    def __sub__(self: 'value[int]', other: uniint) -> 'value[int]': ...
    @overload
    def __sub__(self, other: unifloat) -> 'value[float]': ...
    @overload
    def __sub__(self: 'value[float]', other: NumLike) -> 'value[float]': ...
    @overload
    def __sub__(self, other: AnyNumLike) -> 'value[float] | value[int]': ...
    @scalar_op
    def __sub__(self, other: AnyNumLike) -> Any:
        if isinstance(other, int | float) and other == 0:
            return self
        return add_op('sub', [self, other])

    @overload
    def __rsub__(self: 'value[TNum]', other: TNum) -> 'value[TNum]': ...
    @overload
    def __rsub__(self: 'value[int]', other: int) -> 'value[int]': ...
    @overload
    def __rsub__(self, other: float) -> 'value[float]': ...
    @scalar_op
    def __rsub__(self, other: NumLike) -> Any:
        return add_op('sub', [other, self])

    @overload
    def __mul__(self: 'value[TNum]', other: 'uni[TNum]') -> 'value[TNum]': ...
    @overload
    def __mul__(self: 'value[int]', other: uniint) -> 'value[int]': ...
    @overload
    def __mul__(self, other: unifloat) -> 'value[float]': ...
    @overload
    def __mul__(self: 'value[float]', other: NumLike) -> 'value[float]': ...
    @overload
    def __mul__(self, other: AnyNumLike) -> 'value[float] | value[int]': ...
    @scalar_op
    def __mul__(self, other: AnyNumLike) -> Any:
        if self.dtype == 'float' and isinstance(other, int):
            other = float(other)  # Prevent runtime conversion of consts; TODO: add this for other operations
        if not isinstance(other, value):
            if other == 1:
                return self
            elif other == 0:
                return 0
        if self is other:
            return add_op('square', [self])
        return add_op('mul', [self, other], True)

    @overload
    def __rmul__(self: 'value[TNum]', other: TNum) -> 'value[TNum]': ...
    @overload
    def __rmul__(self: 'value[int]', other: int) -> 'value[int]': ...
    @overload
    def __rmul__(self, other: float) -> 'value[float]': ...
    @scalar_op
    def __rmul__(self, other: NumLike) -> Any:
        return self * other

    @scalar_op
    def __truediv__(self, other: NumLike) -> 'value[float]':
        recip = const_reciprocal(other)
        if recip is not None:
            return add_op('mul', [self, recip], True)
        return add_op('div', [self, other])

    @scalar_op
    def __rtruediv__(self, other: NumLike) -> 'value[float]':
        return add_op('div', [other, self])

    @overload
    def __floordiv__(self: 'value[TNum]', other: 'uni[TNum]') -> 'value[TNum]': ...
    @overload
    def __floordiv__(self: 'value[int]', other: uniint) -> 'value[int]': ...
    @overload
    def __floordiv__(self, other: unifloat) -> 'value[float]': ...
    @overload
    def __floordiv__(self: 'value[float]', other: NumLike) -> 'value[float]': ...
    @overload
    def __floordiv__(self, other: AnyNumLike) -> 'value[float] | value[int]': ...
    @scalar_op
    def __floordiv__(self, other: AnyNumLike) -> Any:
        return int_div_op('floordiv', self, other)

    @overload
    def __rfloordiv__(self: 'value[TNum]', other: TNum) -> 'value[TNum]': ...
    @overload
    def __rfloordiv__(self: 'value[int]', other: int) -> 'value[int]': ...
    @overload
    def __rfloordiv__(self, other: float) -> 'value[float]': ...
    @scalar_op
    def __rfloordiv__(self, other: NumLike) -> Any:
        return int_div_op('floordiv', other, self)

    def __abs__(self: 'value[TNum]') -> 'value[TNum]':
        return cp.abs(self)

    def __neg__(self: 'value[TNum]') -> 'value[TNum]':
        return add_op('neg', [self])

    def __invert__(self: 'value[int]') -> 'value[int]':
        """Logical not of a bool value (~(a > b)), bitwise not of an int value"""
        if self.dtype == 'bool':
            return add_op('eq', [self, 0], True, dtype='bool')
        if transl_type(self.dtype) != 'int':
            raise TypeError(f"~ is not defined for a {self.dtype} value")
        return add_op('bwxor', [self, -1], True)

    @scalar_op
    def __gt__(self, other: AnyNumLike) -> 'value[int]':
        return add_op('gt', [self, other], dtype='bool')

    @scalar_op
    def __lt__(self, other: AnyNumLike) -> 'value[int]':
        return add_op('gt', [other, self], dtype='bool')

    @scalar_op
    def __ge__(self, other: AnyNumLike) -> 'value[int]':
        return add_op('ge', [self, other], dtype='bool')

    @scalar_op
    def __le__(self, other: AnyNumLike) -> 'value[int]':
        return add_op('ge', [other, self], dtype='bool')

    @scalar_op
    def __eq__(self, other: AnyNumLike) -> 'value[int]':  # type: ignore
        return add_op('eq', [self, other], True, dtype='bool')

    @scalar_op
    def __ne__(self, other: AnyNumLike) -> 'value[int]':  # type: ignore
        return add_op('ne', [self, other], True, dtype='bool')

    @overload
    def __mod__(self: 'value[TNum]', other: 'uni[TNum]') -> 'value[TNum]': ...
    @overload
    def __mod__(self: 'value[int]', other: uniint) -> 'value[int]': ...
    @overload
    def __mod__(self, other: unifloat) -> 'value[float]': ...
    @overload
    def __mod__(self: 'value[float]', other: NumLike) -> 'value[float]': ...
    @overload
    def __mod__(self, other: AnyNumLike) -> 'value[float] | value[int]': ...
    @scalar_op
    def __mod__(self, other: AnyNumLike) -> Any:
        return int_div_op('mod', self, other)

    @overload
    def __rmod__(self: 'value[TNum]', other: TNum) -> 'value[TNum]': ...
    @overload
    def __rmod__(self: 'value[int]', other: int) -> 'value[int]': ...
    @overload
    def __rmod__(self, other: float) -> 'value[float]': ...
    @scalar_op
    def __rmod__(self, other: NumLike) -> Any:
        return int_div_op('mod', other, self)

    @overload
    def __pow__(self: 'value[TNum]', other: 'uni[TNum]') -> 'value[TNum]': ...
    @overload
    def __pow__(self: 'value[int]', other: uniint) -> 'value[int]': ...
    @overload
    def __pow__(self, other: unifloat) -> 'value[float]': ...
    @overload
    def __pow__(self: 'value[float]', other: NumLike) -> 'value[float]': ...
    @overload
    def __pow__(self, other: AnyNumLike) -> 'value[float] | value[int]': ...
    def __pow__(self, other: AnyNumLike) -> Any:
        return cp.pow(self, other)

    @overload
    def __rpow__(self: 'value[TNum]', other: TNum) -> 'value[TNum]': ...
    @overload
    def __rpow__(self: 'value[int]', other: int) -> 'value[int]': ...
    @overload
    def __rpow__(self, other: float) -> 'value[float]': ...
    def __rpow__(self, other: NumLike) -> Any:
        return cp.pow(other, self)

    def __hash__(self) -> int:
        return id(self)

    # Bitwise and shift operations for cp[int]
    @scalar_op
    def __lshift__(self, other: uniint) -> 'value[int]':
        return add_op('lshift', [self, other])

    @scalar_op
    def __rlshift__(self, other: uniint) -> 'value[int]':
        return add_op('lshift', [other, self])

    @scalar_op
    def __rshift__(self, other: uniint) -> 'value[int]':
        return add_op('rshift', [self, other])

    @scalar_op
    def __rrshift__(self, other: uniint) -> 'value[int]':
        return add_op('rshift', [other, self])

    @scalar_op
    def __and__(self, other: uniint) -> 'value[int]':
        return add_op('bwand', [self, other], True, dtype=_logic_dtype(self, other))

    @scalar_op
    def __rand__(self, other: uniint) -> 'value[int]':
        return add_op('bwand', [other, self], True, dtype=_logic_dtype(self, other))

    @scalar_op
    def __or__(self, other: uniint) -> 'value[int]':
        return add_op('bwor', [self, other], True, dtype=_logic_dtype(self, other))

    @scalar_op
    def __ror__(self, other: uniint) -> 'value[int]':
        return add_op('bwor', [other, self], True, dtype=_logic_dtype(self, other))

    @scalar_op
    def __xor__(self, other: uniint) -> 'value[int]':
        return add_op('bwxor', [self, other], True, dtype=_logic_dtype(self, other))

    @scalar_op
    def __rxor__(self, other: uniint) -> 'value[int]':
        return add_op('bwxor', [other, self], True, dtype=_logic_dtype(self, other))


uni: TypeAlias = TNum | value[TNum]
"""A number or a copapy value of the same type, e.g. uni[float]"""


class ComplexType:
    """Base class of the complex types (cxvalue and cxtensor). The math
    functions call these methods for them, so they do not depend on the
    complex types."""

    def exp(self) -> Any:
        raise NotImplementedError

    def log(self) -> Any:
        raise NotImplementedError

    def sqrt(self) -> Any:
        raise NotImplementedError

    def __abs__(self) -> Any:
        raise NotImplementedError


def _logic_dtype(a: Any, b: Any) -> str | None:
    """'bool' for a bitwise operation of two booleans"""
    def is_bool(x: Any) -> bool:
        return x.dtype == 'bool' if isinstance(x, value) else isinstance(x, bool)
    return 'bool' if is_bool(a) and is_bool(b) else None


class HeadNode(Node):
    """Base class for scalars stored in the data memory.

    Attributes:
        value: Numeric value written to the memory when loading the program.
        dtype: Data type of the value.
    """
    def __init__(self, value: int | float):
        if isinstance(value, int):
            self.value: int | float =  value
            self.dtype = 'int'
        elif isinstance(value, float):
            self.value =  value
            self.dtype = 'float'
        else:
            raise ValueError(f'Non supported data type: {type(value).__name__}')

        self.name = 'const_' + self.dtype
        self.args = ()


class Constant(HeadNode):
    """Anonymous constant. Constants of equal value and type are merged
    to one node when the graph is canonicalized."""


class Input(HeadNode):
    """Named value (copapy value) that can be changed by Target.write_value.
    Each Input is a distinct node, independent of its initial value."""


class Delay(HeadNode):
    """Value of a net at the previous run of the task computing it (unit
    delay). For the computation it is a head node in the memory of the task:
    it is initialized with the initial value and updated by the task after
    each run. The delayed net is no argument, so feedback loops through
    delays do not make the graph cyclic.

    Attributes:
        input: The delayed net, None until it is set by feedback
    """
    def __init__(self, init: int | float, input: 'Net | None' = None):
        super().__init__(init)
        self.name = 'delay_' + self.dtype
        self.input = input


class TimeStep(HeadNode):
    """Time constant factor * period^exponent of the task (cp.dt for the
    period in seconds), written to the memory of each task using it at
    deployment."""
    def __init__(self, factor: float = 1.0, exponent: int = 1) -> None:
        super().__init__(0.0)
        self.name = 'dt'
        self.factor = factor
        self.exponent = exponent


class Store(Node):
    def __init__(self, input: value[Any] | Net | int | float):
        if isinstance(input, value):
            net = input.net
        elif isinstance(input, Net):
            net = input
        else:
            node = Constant(input)
            net = Net(node.dtype, node)

        self.name = 'store_' + transl_type(net.dtype)
        self.args = (net,)


class Op(Node):
    def __init__(self, typed_op_name: str, args: Sequence[Net], commutative: bool = False):
        self.name: str = typed_op_name
        self.args: tuple[Net, ...] = tuple(args)
        self.commutative = commutative


class ArrayNet(Net):
    """A Net representing a contiguous array of scalars in the heap memory.

    Attributes:
        dtype (str): The element data type.
        length (int): Number of elements.
    """
    def __init__(self, dtype: str, source: Node, length: int):
        super().__init__(dtype, source)
        self.length = length


class ArrayConst(Node):
    """Array with values set at compile time or written by the host."""
    def __init__(self, values: Sequence[int | float], dtype: str):
        self.values = tuple(values)
        self.dtype = dtype
        self.name = 'const_' + dtype + 'arr'
        self.args = ()


class ArrayOp(Op):
    """Operation reading and writing heap memory: the arguments are
    accessed by the stencil through the ref_arg<n> symbols, the result
    through ref_out. Array ops do not preserve the register contents.

    Attributes:
        result: Net the operation writes to (array or scalar)
    """
    def __init__(self, typed_op_name: str, args: Sequence[Net], result_dtype: str, length: int | None = None,
                 inplace: bool = False):
        super().__init__(typed_op_name, args)
        self.result: Net = ArrayNet(result_dtype, self, length) if length else Net(result_dtype, self)
        self.inplace = inplace
        """The result is the memory of the first argument, which the operation
        modifies. It must be the only operation using the first argument."""


class ArrayDelay(Node):
    """Array state of a task, the array counterpart of Delay: the value of an
    array net at the previous run of the task. The memory is initialized with
    the initial values and updated by the task after each run. If the delayed
    net is the result of an in-place operation on the state, the update needs
    no copy.

    Attributes:
        values: Initial values
        dtype: Element type
        input: The delayed array net, None until it is set
    """
    def __init__(self, values: Sequence[int | float], dtype: str, input: 'ArrayNet | None' = None):
        self.values = tuple(values)
        self.dtype = dtype
        self.name = 'delay_' + dtype + 'arr'
        self.args = ()
        self.input = input


class ArrayPack(Node):
    """Array built from scalar values. It is no stencil, the compiler
    stores each scalar into the memory of the corresponding array element.

    Attributes:
        result: The array net
        elements: Nets of the array elements, aliases into the array memory
    """
    def __init__(self, args: Sequence[Net], dtype: str):
        assert all(transl_type(a.dtype) == dtype for a in args), "All values must have the type of the array"
        self.name = 'pack_' + dtype + 'arr'
        self.args = tuple(args)
        self.result = ArrayNet(dtype, self, len(args))
        self.elements = [Net(dtype, ArrayElement(self.result, i)) for i in range(len(args))]


class ArrayElement(Node):
    """Scalar element of an array at a constant index. It is no stencil
    but an alias to the memory of the array element.

    Attributes:
        index: Index of the element in the array
        dtype: Type the element is read as, it differs from the type of the
            array if the bit pattern of the element is reinterpreted
    """
    def __init__(self, array_net: ArrayNet, index: int, dtype: str | None = None):
        assert 0 <= index < array_net.length, f"Index {index} out of bounds for length {array_net.length}"
        self.name = 'element_' + array_net.dtype
        self.args = (array_net,)
        self.index = index
        self.dtype = dtype or array_net.dtype


# Nets of the anonymous constants in use, by type and value
_constant_nets: 'weakref.WeakValueDictionary[tuple[type, int | bytes], Net]' = weakref.WeakValueDictionary()


@overload
def value_from_number(val: int) -> value[int]: ...
@overload
def value_from_number(val: float) -> value[float]: ...
def value_from_number(val: int | float) -> value[Any]:
    """Anonymous constant that can be removed during optimization. Constants
    of the same type and value share one node: they can not change, so the
    canonicalization of the graph has nothing to merge and to rebuild for them."""
    # Floats by bit pattern: 0.0 and -0.0 are different constants
    key = (float, struct.pack('d', val)) if isinstance(val, float) else (type(val), val)
    net = _constant_nets.get(key)
    if net is None:
        new_node = Constant(val)
        net = _constant_nets[key] = Net(new_node.dtype, new_node)
    return value(net)


def select_by_mask(mask: value[int], x: Any, y: Any) -> Any:
    """x if all bits of the int mask are set, y if no bit is set. The operand that
    is not selected is replaced by zero by its bit pattern, so the result is exact
    and inf or nan in that operand have no effect. Constant zeros generate no code."""
    kept_x = x if not isinstance(x, value) and x == 0 else add_op('mask', [x, mask])
    kept_y = y if not isinstance(y, value) and y == 0 else add_op('masknot', [y, mask])
    return kept_x + kept_y


def to_float(val: value[Any]) -> value[float]:
    """Convert an int value to float: constants at trace time, variables by
    the float_int stencil. Float values are returned unchanged."""
    if transl_type(val.dtype) != 'int':
        return val
    source = val.net.source
    if isinstance(source, Constant):
        return value_from_number(float(source.value))
    return add_op('float', [val])


def const_reciprocal(d: Any) -> float | None:
    """Reciprocal for replacing a true division by a divisor known at trace
    time (a number or an anonymous constant) with a multiplication. The
    result can differ from the division in the last bit. None for variable
    divisors and for divisors whose reciprocal is not a normal float32
    (0, inf, nan and magnitudes beyond 2**126) to keep the division."""
    if isinstance(d, value):
        if d.dtype == 'bool' or not isinstance(d.net.source, Constant):
            return None
        d = d.net.source.value
    if isinstance(d, bool) or not isinstance(d, int | float):
        return None
    if not 2.0 ** -126 <= abs(d) <= 2.0 ** 126:
        return None
    return 1.0 / d


def int_div_op(op: str, a: AnyNumLike, b: AnyNumLike) -> value[Any]:
    """Floor division ('floordiv') or modulo ('mod') rounded towards -inf like
    in Python. For int operands with a divisor known at trace time (a number
    or an anonymous constant) a division by zero raises ZeroDivisionError
    here, divisions by 1, -1 and powers of 2 need no division, and other
    divisors use the stencil variant without handling of the operands the
    division instruction traps for. With a variable divisor x // 0 gives 0
    and x % 0 gives x at runtime."""
    def is_int(x: Any) -> bool:
        return transl_type(x.dtype) == 'int' if isinstance(x, value) else isinstance(x, int)

    if not (is_int(a) and is_int(b)):
        return add_op(op, [a, b])
    if isinstance(b, value):
        source = b.net.source
        if not isinstance(source, Constant):
            return add_op(op, [a, b])  # Variable divisor
        d = int(source.value)
    else:
        d = int(b)
    if d == 0:
        raise ZeroDivisionError('integer division or modulo by zero')

    a_val = a if isinstance(a, value) else value_from_number(int(a))
    if op == 'mod':
        if d in (1, -1):
            return value_from_number(0)
        if d > 0 and d & (d - 1) == 0:
            return add_op('bwand', [a_val, d - 1])
        return add_op('modc', [a_val, d])
    if d == 1:
        return value(a_val.net, 'int')
    if d == -1:
        return add_op('neg', [a_val])
    if d > 0 and d & (d - 1) == 0:
        return add_op('rshift', [a_val, d.bit_length() - 1])  # Arithmetic shift rounds towards -inf
    return add_op('floordivc', [a_val, d])


def add_op(op: str, args: list[AnyNumLike], commutative: bool = False, dtype: str | None = None) -> value[Any]:
    arg_values = [a if isinstance(a, value) else value_from_number(a) for a in args]
    arg_dtypes = [a.dtype for a in arg_values]

    typed_op = '_'.join([op] + [transl_type(a.dtype) for a in arg_values])

    if typed_op not in generic_sdb.stencil_definitions and any(transl_type(a.dtype) == 'int' for a in arg_values):
        # Float-only operations and operations with mixed argument types
        # have only float stencils: convert the int arguments
        converted = [to_float(a) for a in arg_values]
        if commutative:
            # A converted variable is computed last and is still in register 0
            def computed(new: value[Any], old: value[Any]) -> bool:
                return new is not old and not isinstance(new.net.source, HeadNode)
            pairs = list(zip(converted, arg_values))
            converted = [n for n, o in pairs if computed(n, o)] + [n for n, o in pairs if not computed(n, o)]
        arg_values = converted
        typed_op = '_'.join([op] + [transl_type(a.dtype) for a in arg_values])

    if typed_op not in generic_sdb.stencil_definitions:
        raise NotImplementedError(f"Operation {op} not implemented for {' and '.join(arg_dtypes)}")

    result_type = generic_sdb.stencil_definitions[typed_op].split('_')[0]

    result_net = Net(result_type, Op(typed_op, [av.net for av in arg_values], commutative))

    if dtype:
        result_type = dtype

    return value(result_net, result_type)
