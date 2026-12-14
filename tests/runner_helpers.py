"""Shared helpers for tests running compiled copapy programs with a coparun runner"""
import math
import operator
import os
import re
import statistics
import struct
import subprocess
import warnings
from typing import Any, Callable, Sequence

import pytest

import copapy as cp
import copapy.backend as backend
from copapy import NumLike, iif, value, vector, _binwrite, filters
from copapy._stencils import stencil_database
from copapy._arrays import _add_array_op
from copapy._basic_types import value_from_number
from copapy.backend import Store, add_read_value_remote, compile_to_dag

# Relative path with native separators, on Windows .exe is appended automatically
NATIVE_RUNNER = os.path.normpath('build/runner/coparun')

# Stencil architectures with the fast math functions of stencils/cmsis_libm.c
# (MATH=fast in tools/build_stencils.sh): sin and cos of CMSIS-DSP are based
# on a table with linear interpolation, error up to 2e-5
FAST_MATH_ARCHS = ('armv7mthumb', 'armv7mthumb_fpv5', 'armv8mthumb', 'riscv32imafc', 'tricore')
FAST_MATH_TOL = 5e-5


def trig_tol(tol: float = 1e-5) -> float:
    """Tolerance for results depending on sin or cos, larger for the
    architectures with fast math functions (FAST_MATH_ARCHS).

    Arguments:
        tol: tolerance for all other targets
    """
    if os.environ.get('CP_TARGET_ARCH', '') in FAST_MATH_ARCHS:
        return max(tol, FAST_MATH_TOL)
    return tol


def qemu_command(qemu: str, guest_base: bool = False) -> list[str]:
    """Command prefix for running a runner of a foreign architecture with qemu-user.

    On Windows qemu-user from WSL is used (sudo apt install qemu-user).

    Arguments:
        qemu: qemu-user executable, e.g. 'qemu-arm'
        guest_base: On WSL1 qemu can not reserve the low 4 GiB guest address space
            for 32 bit guests, the guest base must be placed above it with -B
    """
    if os.name == 'nt':
        return ['wsl', qemu] + (['-B', '0x100000000'] if guest_base else [])
    return [qemu]


def check_for_qemu(qemu: Sequence[str]) -> bool:
    try:
        result = subprocess.run(list(qemu) + ['--version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    except Exception:
        return False
    return result.returncode == 0


def run_command(command: list[str]) -> str:
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf8', check=False)
    assert result.returncode != 11, f"SIGSEGV (segmentation fault)\n -Error occurred: {result.stderr}\n -Output: {result.stdout}"
    assert result.returncode == 0, f"\n -Error occurred: {result.stderr}\n -Output: {result.stdout}\n -Return code: {result.returncode}"
    return result.stdout


def parse_results(log_text: str) -> dict[int, bytes]:
    """Returns the data of all READ_DATA outputs of a runner by address"""
    regex = r"^READ_DATA offs=(\d*) size=(\d*) data=(.*)$"
    var_dict: dict[int, bytes] = {}

    for match in re.finditer(regex, log_text, re.MULTILINE):
        data = bytes(int(v, base=16) for v in match.group(3).strip().split(' '))
        if len(data) <= 8:
            var_dict[int(match.group(1))] = data

    return var_dict


def write_program(ret: Sequence[Any], sdb: stencil_database, path: str) -> dict[Any, tuple[int, int, str]]:
    """Compile the values in ret to a runner command file that runs the program and
    reads back all values. Additionally a '-dump' file is written that dumps the
    patched code instead of running it (for debugging).

    Returns:
        Variable layout of the compiled program
    """
    dw, variables = compile_to_dag([Store(r) for r in ret], sdb)

    du = dw.copy()
    du.write_com(_binwrite.Command.DUMP_CODE)
    du.to_file(path.replace('.copapy', '-dump.copapy'))

    dw.write_com(_binwrite.Command.RUN_PROG)
    for v in ret:
        assert isinstance(v, value)
        add_read_value_remote(dw, variables, v.net)
    dw.write_com(_binwrite.Command.END_COM)
    dw.to_file(path)

    return variables


def run_program(runner: str, path: str, qemu: Sequence[str] = ()) -> str | None:
    """Run a command file written by write_program (the dump file first, which writes
    the patched code to <path>.bin) and check for a successful return.

    Arguments:
        runner: path of the runner executable
        path: command file
        qemu: command prefix for running a runner of a foreign architecture

    Returns:
        Runner output or None if runner or qemu are not available (test skipped with a warning)
    """
    if qemu and not check_for_qemu(qemu):
        warnings.warn(f"{qemu[-1] if qemu[0] != 'wsl' else qemu[1]} not found, test with {runner} skipped!", UserWarning)
        return None
    if not os.path.isfile(runner) and not os.path.isfile(runner + '.exe'):
        warnings.warn(f"{runner} not found, test skipped!", UserWarning)
        return None

    run_command(list(qemu) + [runner, path.replace('.copapy', '-dump.copapy'), path + '.bin'])
    result = run_command(list(qemu) + [runner, path])

    print('* Output from runner:\n--')
    print(result)
    print('--')

    assert 'Return value: 1' in result
    return result


def check_results(result: str, ret_test: Sequence[Any], ret_ref: Sequence[Any],
                  variables: dict[Any, tuple[int, int, str]], sdb: stencil_database,
                  rel: float = 1e-5, abs_tol: float | None = None) -> None:
    """Compare the values read back by the runner with reference values"""
    result_data = parse_results(result)

    for test, ref in zip(ret_test, ret_ref):
        assert isinstance(test, value)
        address = variables[test.net][0]
        data = result_data[address]
        if test.dtype == 'int':
            val = int.from_bytes(data, sdb.byteorder, signed=True)
        elif test.dtype == 'bool':
            val = bool.from_bytes(data, sdb.byteorder)
        elif test.dtype == 'float':
            en = {'little': '<', 'big': '>'}[sdb.byteorder]
            val = struct.unpack(en + 'f', data)[0]
            assert isinstance(val, float)
        else:
            raise Exception(f"Unknown type: {test.dtype}")
        print('+', val, ref, test.dtype, f"  addr={address}")
        for t in (int, float, bool):
            assert isinstance(val, t) == isinstance(ref, t), f"Result type does not match for {val} and {ref}"
        assert val == pytest.approx(ref, rel, abs_tol), f"Result does not match: {val} and reference: {ref}"  # pyright: ignore[reportUnknownMemberType]


def ops_program(c_i: NumLike, c_f: NumLike, c_b: NumLike) -> list[NumLike]:
    """Common test program for the operations. Called with copapy values
    for the test and with Python numbers for the reference."""
    def arithmetic(c1: NumLike) -> list[NumLike]:
        return [c1 / 4, c1 / -4, c1 // 4, c1 // -4, (c1 * -1) // 4,
                c1 * 4, c1 * -4,
                c1 + 4, c1 - 4,
                c1 > 2, c1 > 100, c1 < 4, c1 < 100,
                c1 / 4.44, c1 / -4.44, c1 // 4.44, c1 // -4.44, (c1 * -1) // 4.44,
                c1 * 4.44, c1 * -4.44,
                c1 + 4.44, c1 - 4.44,
                c1 > 100.11, c1 < 4.44, c1 < 100.11]

    def iiftests(c1: NumLike) -> list[NumLike]:
        return [iif(c1 > 5, 8, 9),
                iif(c1 < 5, 8.5, 9.5),
                iif(1 > 5, 3.3, 8.8) + c1,
                iif(1 < 5, c1 * 3.3, 8.8),
                iif(c1 < 5, c1 * 3.3, 8.8)]

    return (arithmetic(c_i) + arithmetic(c_f) +
            [c_i / 4, c_i == 9, c_i == 4, c_i != 9, c_i != 4, c_i % 2] +
            [c_b == True, c_b == False, c_b != True, c_b != False, c_b / 2, c_b + 2] +  # noqa: E712
            iiftests(c_i) + iiftests(c_f))


def ops_test_values() -> tuple[list[NumLike], list[NumLike]]:
    """Returns the ops test program and its reference values"""
    return ops_program(value(9), value(1.111), value(True)), ops_program(9, 1.111, True)


TRIG_VALS = [0.0, 0.0001, 0.5, 1.5, 2.5, 3.5, 6.28318530718, 8.25, 100.0, 100000.0,
             -0.0001, -0.5, -1.5, -2.5, -3.5, -6.28318530718, -8.25, -100.0, -100000.0]
ARC_VALS = [-1.0, -0.95, -0.5, -0.01, 0.0, 0.01, 0.5, 0.95, 1.0]
SIGNED_VALS = [-1000.5, -2.5, 0.0, 2.5, 1000.5]
def int_pow(x: int, y: int) -> int:
    """Reference of the int power stencil: 1 / x^-y truncated towards zero for
    negative exponents, wrap around of 32 bit ints on overflow"""
    if y < 0:
        r = 1 if x == 1 else (-1 if y % 2 else 1) if x == -1 else 0
    else:
        r = x ** y
    return (r + 2**31) % 2**32 - 2**31


BINARY_VALS = [(1.0, 3.0), (-1.0, -3.0), (-1.0, 3.0), (1.0, 0.0), (0.0, 3.0), (0.5, -3.0), (2.5, 2.111)]


def math_program(val: Any) -> list[NumLike]:
    """Program calling all math functions. val converts the inputs: cp.value for
    the test and a no-op for the Python reference."""
    ret: list[NumLike] = []
    for func, args in [(cp.sqrt, [0.0, 0.0001, 0.5, 2.0, 6.25, 100000.0]),
                       (cp.exp, [-10.0, -1.0, 0.0, 0.5, 2.5, 10.0]),
                       (cp.log, [0.0001, 0.5, 0.999, 1.0, 2.5, 100000.0]),
                       (cp.sin, TRIG_VALS),
                       (cp.cos, TRIG_VALS),
                       (cp.tan, TRIG_VALS),
                       (cp.tanh, [-20.0, -1.0, -0.1, 0.0, 0.0001, 0.3, 2.5]),
                       (cp.asin, ARC_VALS),
                       (cp.acos, ARC_VALS),
                       (cp.atan, ARC_VALS + [-1000.0, -2.0, 10.0]),
                       (cp.abs, SIGNED_VALS),
                       (cp.sign, SIGNED_VALS),
                       (cp.nn.relu, SIGNED_VALS),
                       (cp.nn.sigmoid, [-20.0, -1.0, 0.0, 2.5, 20.0]),
                       (backend.get_42, [1.0])]:
        ret += [func(val(a)) for a in args]

    # Integer arguments
    ret += [cp.abs(val(-9)), cp.sign(val(-9)), cp.sign(val(0)), cp.sign(val(7)), cp.sqrt(val(9)),
            cp.minimum(val(-9), 5), cp.maximum(val(-9), 5), cp.clamp(val(-9), -5, 5), cp.nn.relu(val(-9))]

    # Both arguments variable, only the first or only the second one
    for func2 in (cp.atan2, cp.pow, cp.minimum, cp.maximum):
        for a, b in BINARY_VALS:
            ret += [func2(val(a), val(b)), func2(val(a), b), func2(a, val(b))]

    ret += [cp.clamp(val(x), 0.0, 1.0) for x in (-2.5, 0.3, 2.5)]
    ret += [cp.clamp(val(-7.0), val(-5.0), -1.0), cp.clamp(val(0.5), -1.0, val(0.25))]

    ret += [val(2.5) ** 2, val(9) ** 2, cp.pow(val(9), -1), val(9) ** 0.5, val(9) ** 2.111, val(2.5) ** -2, 2 ** val(2.5)]
    return ret


def math_test_values() -> tuple[list[NumLike], list[NumLike]]:
    """Returns the math test program and its reference values"""
    return math_program(value), math_program(lambda x: x)


def vector_program(v1: vector[Any], v2: vector[Any], vi: vector[Any]) -> list[NumLike]:
    """Program with vector operations, returns all resulting scalars"""
    def flat(*items: Any) -> list[NumLike]:
        return [x for item in items for x in (item.values if isinstance(item, vector) else [item])]

    t1 = cp.vector([10, 11, 12]) + vi
    t3 = cp.vector([1 / (i + 1) for i in range(3)]) * v1

    return flat(t1, t1.sum(), ((t3 * t1) * 2).sum(), ((t3 * t1) * 2).magnitude(),
                v1 + v2, v1 - v2, v1 * v2, v1 / v2, v1 ** 2, 2.5 - v1, 2.5 / v1, -v2,
                v1 > 1.5, v2 < 0.0, v1 == cp.vector([1.0, 5.0, 3.0]),
                v1.dot(v2), v1 @ v2, v1.cross(v2), v1.sum(), v1.magnitude(), v1.normalize(),
                v1.map(lambda x: x * x + 1),
                cp.distance(v1, v2), cp.scalar_projection(v1, v2), cp.vector_projection(v1, v2),
                cp.angle_between(v1, v2), cp.rotate_vector(v1, cp.vector([0.0, 0.0, 1.0]), 1.234),
                cp.sqrt(v1), cp.sin(v2), cp.exp(v1), cp.atan2(v1, v2),
                cp.minimum(v1, v2), cp.maximum(v1, 2.0), cp.clamp(v2, -1.0, 2.0), cp.abs(v2),
                cp.concat([v1, v2]).sum())


def vector_test_values() -> tuple[list[NumLike], list[NumLike]]:
    """Returns the vector test program and its reference values"""
    a = [1.0, 2.0, 3.0]
    b = [4.0, -5.0, 6.5]
    ret_test = vector_program(cp.vector(value(x) for x in a), cp.vector(value(x) for x in b), cp.vector(value(i) for i in range(3)))
    ret_ref = vector_program(cp.vector(a), cp.vector(b), cp.vector(range(3)))
    return ret_test, ret_ref


def array_test_values() -> tuple[list[NumLike], list[NumLike]]:
    """Returns a program with array stencils and its reference values. The array
    results are checked element-wise by reading the array memory as scalars."""
    n = 11  # not a multiple of the SIMD width or the unrolling of the reductions
    fa = [i * 0.75 - 3.2 for i in range(n)]
    fb = [(i * 5) % 7 + 0.5 for i in range(n)]
    ia = [i * 3 - 10 for i in range(n)]
    ib = [(i * 7) % 5 + 1 for i in range(n)]
    rows = [[(r * 3 + i) % 4 - 1.5 for i in range(n)] for r in range(3)]
    arrays: dict[int, cp.array[Any]] = {id(fa): cp.array(fa), id(fb): cp.array(fb), id(ia): cp.array(ia), id(ib): cp.array(ib)}
    fs, i_s = value(1.5), value(3)

    ret_test: list[NumLike] = []
    ret_ref: list[NumLike] = []

    def add(result: Any, ref: list[NumLike]) -> None:
        if isinstance(result, cp.array):
            ret_test.extend(result.element(i) for i in range(result.size))
            ret_ref.extend(ref)
        else:
            ret_test.append(result)
            ret_ref.extend(ref)

    for f in (operator.add, operator.sub, operator.mul, operator.truediv):
        for x, y in [(fa, fb), (fa, ib), (ia, fb), (ia, ib)]:
            ax, ay = arrays[id(x)], arrays[id(y)]
            add(f(ax, ay), [f(p, q) for p, q in zip(x, y)])
            add(f(ax, fs), [f(p, 1.5) for p in x])
            add(f(i_s, ay), [f(3, q) for q in y])

    for x, y in [(fa, fb), (ia, ib), (ia, fb)]:
        ax, ay = arrays[id(x)], arrays[id(y)]
        add(ax.sum(), [sum(x)])
        add(ax @ ay, [sum(p * q for p, q in zip(x, y))])

    add(cp.array(rows) @ arrays[id(fb)], [sum(p * q for p, q in zip(r, fb)) for r in rows])

    # Scalar operations on array elements and reduction results
    af = arrays[id(fa)]
    add((af * fs)[3] * 2 + cp.sqrt(arrays[id(fb)].sum()), [fa[3] * 1.5 * 2 + sum(fb) ** 0.5])

    # Matrix products, strided copies (transpose, slices, broadcasting) and packed values
    ma = [[(r * 5 + c) % 7 - 3.5 for c in range(6)] for r in range(4)]
    mi = [[(r * 3 + c) % 5 - 2 for c in range(3)] for r in range(6)]
    am, ai = cp.array(ma), cp.array(mi)
    add(am @ ai, [sum(ma[r][k] * mi[k][c] for k in range(6)) for r in range(4) for c in range(3)])
    add(ai.T @ ai, [sum(mi[k][r] * mi[k][c] for k in range(6)) for r in range(3) for c in range(3)])
    add(am.T, [ma[r][c] for c in range(6) for r in range(4)])
    add(am[1:, ::2], [ma[r][c] for r in range(1, 4) for c in range(0, 6, 2)])
    add(am[:, 4] + cp.array([[1.0], [2.0]]), [ma[r][4] + b for b in (1.0, 2.0) for r in range(4)])
    packed = cp.array([fs, fs * fs, 0.5, fs + 1.0])
    add(packed * packed[1], [v * 2.25 for v in (1.5, 2.25, 0.5, 2.5)])

    # Sorting network (lengths not a power of 2, equal elements) and median
    for data in ([3.5, -1.0, 2.0, -1.0, 7.25, 0.0, 2.0], [5, -3, 5, 0, 12, -3, 7, 1, 0, 9, -8, 5, 2], [4.0], [2, 1]):
        arr = cp.array(data)  # sorted at runtime by the kernel
        add(arr.sort(), sorted(data))
        add(arr.argsort(), sorted(range(len(data)), key=lambda i: data[i]))
        add(arr.min(), [min(data)])
        add(arr.max(), [max(data)])
    data_f = [v * 0.75 for v in fa]
    vec = cp.vector(value(v) * fs * 0.5 for v in fa)  # computed float values
    add(filters.median(vec), [statistics.median(v * 0.75 for v in fa)])
    add(filters.median(cp.vector(vec.values[:6])), [statistics.median(data_f[:6])])

    # Indices computed at runtime (clamped, negative counted from the end): the offset of
    # the strided copy is packed into its parameters, constant parameters at load time
    ri, rj, rn, ro = value(2), value(1), value(-1), value(9)
    add(am[ri, rj], [ma[2][1]])
    add(am[rn], ma[3])
    add(am[:, ro], [ma[r][5] for r in range(4)])
    add(cp.vector(fa)[ri - 3], [fa[-1]])  # lookup table from a constant vector
    add(ai[rj, 0:2] * 2, [v * 2 for v in mi[1][0:2]])

    # Convolution (numpy.convolve) by the conv2d stencil, computed kernel
    kern = [0.5, -1.0, 0.25, 2.0]
    for mode, start, length in (('full', 0, 14), ('same', 1, 11), ('valid', 3, 8)):
        conv = filters.convolve(vec, cp.vector(value(k) for k in kern), mode)
        full = [sum(data_f[i] * kern[k - i] for i in range(11) if 0 <= k - i < 4) for k in range(14)]
        add(cp.array(list(conv.values)), full[start:start + length])

    # Element-wise functions
    pos = [v * v + 0.5 for v in fa]
    apos = arrays[id(fa)] * arrays[id(fa)] + 0.5
    for func, ref_func in [(cp.sqrt, math.sqrt), (cp.exp, lambda v: math.exp(v * 0.1)), (cp.log, math.log),
                           (cp.sin, math.sin), (cp.cos, math.cos), (cp.tan, lambda v: math.tan(v * 0.1)), (cp.atan, math.atan),
                           (cp.tanh, lambda v: math.tanh(v * 0.1))]:
        scaled = func in (cp.exp, cp.tan, cp.tanh)  # moderate function values
        add(func(apos * 0.1 if scaled else apos), [ref_func(v) for v in pos])
    unit = [v / 12.0 for v in fa]
    add(cp.asin(arrays[id(fa)] / 12.0), [math.asin(v) for v in unit])
    add(cp.acos(arrays[id(fa)] / 12.0), [math.acos(v) for v in unit])
    add(cp.abs(arrays[id(fa)]), [abs(v) for v in fa])
    add(cp.abs(arrays[id(ia)]), [abs(v) for v in ia])
    add(cp.sqrt(arrays[id(ib)]), [math.sqrt(v) for v in ib])
    add(arrays[id(fb)] ** arrays[id(fa)], [p ** q for p, q in zip(fb, fa)])
    add(apos ** fs, [p ** 1.5 for p in pos])
    add(i_s ** arrays[id(fa)], [3 ** q for q in fa])
    add(arrays[id(ib)] ** arrays[id(ia)], [int_pow(p, q) for p, q in zip(ib, ia)])
    add(cp.atan2(arrays[id(fa)], arrays[id(ib)]), [math.atan2(p, q) for p, q in zip(fa, ib)])
    add(cp.atan2(arrays[id(ia)], fs), [math.atan2(p, 1.5) for p in ia])
    add(cp.atan2(fs, arrays[id(fa)]), [math.atan2(1.5, q) for q in fa])

    # Convolutions with padding and stride: input 2 x 5 x 9, kernels 3 x 2 x 3 x 3
    cx = [[[(q * 11 + r * 5 + c * 3) % 7 - 3.0 for c in range(9)] for r in range(5)] for q in range(2)]
    cw = [[[[(o * 7 + q * 5 + r * 3 + c) % 5 * 0.25 - 0.5 for c in range(3)] for r in range(3)] for q in range(2)] for o in range(3)]
    cb = [0.5, -1.0, 2.0]

    def conv_ref(o: int, oy: int, ox: int) -> float:
        return cb[o] + sum(cw[o][q][ky][kx] * cx[q][oy * 2 - 1 + ky][ox - 1 + kx] for q in range(2) for ky in range(3)
                           for kx in range(3) if 0 <= oy * 2 - 1 + ky < 5 and 0 <= ox - 1 + kx < 9)

    add(cp.nn.conv2d(cp.array(cx), cp.array(cw), cp.array(cb), stride=(2, 1), padding=1),
        [conv_ref(o, oy, ox) for o in range(3) for oy in range(3) for ox in range(9)])
    c1 = [[[(o * 3 + q * 2 + k) % 4 * 0.5 - 0.75 for k in range(3)] for q in range(5)] for o in range(2)]
    add(cp.nn.conv1d(cp.array(cx[0]), cp.array(c1), padding=1),
        [sum(c1[o][q][k] * cx[0][q][i - 1 + k] for q in range(5) for k in range(3) if 0 <= i - 1 + k < 9)
         for o in range(2) for i in range(9)])

    # Pooling with padding and stride (window 3 x 2), element-wise minimum and maximum
    def pool_window(q: int, oy: int, ox: int) -> list[float]:
        return [cx[q][iy][ix] for iy in range(oy * 2 - 1, oy * 2 + 2) for ix in range(ox - 1, ox + 1)
                if 0 <= iy < 5 and 0 <= ix < 9]

    pool_index = [(q, oy, ox) for q in range(2) for oy in range(3) for ox in range(10)]
    add(cp.nn.max_pool2d(cp.array(cx), (3, 2), (2, 1), 1), [max(pool_window(*i)) for i in pool_index])
    add(cp.nn.avg_pool2d(cp.array(cx), (3, 2), (2, 1), 1), [sum(pool_window(*i)) / 6 for i in pool_index])
    add(cp.nn.relu(arrays[id(fa)]), [max(p, 0.0) for p in fa])
    add(cp.maximum(arrays[id(ia)], arrays[id(fb)]), [float(max(p, q)) for p, q in zip(ia, fb)])
    add(cp.minimum(fs, arrays[id(ia)]), [float(min(1.5, q)) for q in ia])

    # Comparisons (int result)
    add(arrays[id(fa)] > arrays[id(ib)], [int(p > q) for p, q in zip(fa, ib)])
    add(arrays[id(ia)] >= 2, [int(p >= 2) for p in ia])
    add(arrays[id(fa)] < fs, [int(p < 1.5) for p in fa])
    add(arrays[id(ia)] <= arrays[id(ib)], [int(p <= q) for p, q in zip(ia, ib)])

    # Singular value decomposition (tall, wide, rank deficient) compared to the
    # trace-time decomposition in double precision. Singular vectors are only
    # defined up to their sign: compared are the products u[i][c] * vh[c][j]
    svd_inputs = ([[2.0, -1.0, 0.5], [0.0, 1.5, 1.0], [1.0, 0.5, -2.0], [0.5, 0.0, 1.0]],
                  [[1.0, 2.0, 0.0, -1.0], [0.5, -1.5, 2.5, 0.0]],
                  [[1.0, 2.0], [2.0, 4.0], [-1.0, -2.0]])
    for mat in svd_inputs:
        m, n = len(mat), len(mat[0])
        k = min(m, n)
        u, s, vh = cp.svd(cp.tensor([[value(x) for x in row] for row in mat]))
        u_ref, s_ref, vh_ref = cp.svd(cp.tensor(mat))
        for c in range(k):
            add(s.values[c], [s_ref.values[c]])
            if s_ref.values[c] > 1e-3:  # vectors of zero singular values are arbitrary
                for i in range(m):
                    for j in range(n):
                        add(u.values[i * k + c] * vh.values[c * n + j],
                            [u_ref.values[i * k + c] * vh_ref.values[c * n + j]])

    # Fourier transforms (radix-2 FFT, direct DFT for other lengths, real input,
    # hermitian input) compared to the trace-time transform in double precision,
    # and a gradient through the transform (adjoint transform, scatter of the
    # strided copies)
    def add_parts(result: Any, ref: Any) -> None:
        parts = [(result.real, ref.real), (result.imag, ref.imag)] if isinstance(result, cp.cxtensor) else [(result, ref)]
        for got, expected in parts:
            for v, r in zip(got.values, expected.values):
                add(v, [r])

    signal = [[math.sin(1.3 * j + 0.2), math.cos(0.7 * j)] for j in range(8)]
    for n_fft in (8, 6):
        sig = cp.cxtensor(cp.tensor([value(p[0]) for p in signal[:n_fft]]), cp.tensor([value(p[1]) for p in signal[:n_fft]]))
        sig_ref = cp.cxtensor(cp.tensor([p[0] for p in signal[:n_fft]]), cp.tensor([p[1] for p in signal[:n_fft]]))
        add_parts(cp.fft.fft(sig), cp.fft.fft(sig_ref))
        add_parts(cp.fft.rfft(sig.real, n_fft + 1), cp.fft.rfft(sig_ref.real, n_fft + 1))
        add_parts(cp.fft.irfft(sig, n_fft), cp.fft.irfft(sig_ref, n_fft))
    xs = [value(p[0]) for p in signal]
    grads = cp.grad((cp.fft.rfft(cp.tensor(xs)).abs2() * [1.0, 0.5, 0.25, 2.0, 1.5]).sum(), xs)
    spec_ref = cp.fft.fft([p[0] for p in signal])
    w = [1.0, 0.5, 0.25, 2.0, 1.5, 0.0, 0.0, 0.0]  # Weights of the bins 0 to 4
    # d/dx_j of sum_k w_k |X_k|^2 = 2 Re(sum_k w_k conj(X_k) e^(-2 pi i j k / 8))
    for j, g in enumerate(grads):
        add(g, [2.0 * sum(w[k] * (spec_ref.real.values[k] * math.cos(2 * math.pi * j * k / 8) -
                                  spec_ref.imag.values[k] * math.sin(2 * math.pi * j * k / 8)) for k in range(8))])

    # Ring buffer stencils: in-place write of an element and of a block of
    # elements (runtime index), copy rotated by a runtime start element
    def put(values: list[Any], sample: Any, index: value[int], m: int) -> cp.array[Any]:
        buffer = cp.array(values)
        node = _add_array_op('put32_arr', [buffer.net, sample.net, index.net, value_from_number(m).net],
                             buffer.size, buffer.net.dtype, inplace=True)
        return cp.array._from_net(node.result, buffer.shape)  # type: ignore[arg-type]

    def roll(values: list[Any], start: value[int]) -> cp.array[Any]:
        buffer = cp.array(values)
        node = _add_array_op('roll32_arr', [buffer.net, start.net, value_from_number(buffer.size).net],
                             buffer.size, buffer.net.dtype)
        return cp.array._from_net(node.result, buffer.shape)  # type: ignore[arg-type]

    add(put(fa, fs, i_s, 1), [1.5 if i == 3 else p for i, p in enumerate(fa)])
    add(put(ia, cp.array([7, 8]), i_s, 2), [7 if i == 6 else 8 if i == 7 else p for i, p in enumerate(ia)])
    add(roll(fa, i_s), [p for p in fa[3:] + fa[:3]])
    add(roll(ia, i_s + 7), [p for p in ia[10:] + ia[:10]])

    return ret_test, ret_ref


TEST_PROGRAMS = {
    'ops': ops_test_values,
    'math': math_test_values,
    'vector': vector_test_values,
    'array': array_test_values,
}


def run_runner_test(name: str, arch: str, runner: str, qemu: Sequence[str] = (), tol: float | None = None,
                    run: Callable[[str, str, Sequence[str]], str | None] = run_program) -> None:
    """Compile the test program name ('ops', 'math' or 'vector') for arch,
    run it on the runner and compare the results with the Python reference

    Arguments:
        name: test program
        arch: stencil architecture, 'native' for the stencils of this machine
        runner: path of the runner executable
        qemu: command prefix for running a runner of a foreign architecture
        tol: relative and absolute tolerance of the results (default: 1e-5,
            FAST_MATH_TOL for the architectures with fast math functions)
        run: function running the command file on the runner, returns its output
    """
    if tol is None:
        tol = FAST_MATH_TOL if arch in FAST_MATH_ARCHS else 1e-5
    ret_test, ret_ref = TEST_PROGRAMS[name]()
    assert len(ret_test) == len(ret_ref)

    sdb = backend.stencil_db_from_package(arch)
    path = f'build/runner/test-{arch}-{name}.copapy'
    variables = write_program(ret_test, sdb, path)

    result = run(runner, path, qemu)
    if result is not None:
        check_results(result, ret_test, ret_ref, variables, sdb, rel=tol, abs_tol=tol)
