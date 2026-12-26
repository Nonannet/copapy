"""Compute speed of the boards running the Zephyr runner (targets/zephyr).

Each case is one job of a task without period (exec), timed on the board by
the runner: the CPU time of the job (see measured_job in src/coparun/tasks.c),
without the serial link and without the copies of inputs and outputs. The
results are compared with the results of a LocalTarget.

Every case is larger than the L1 caches of the boards: the scalar cases (one
stencil per operation) in code, the array cases in data. So the warm jobs
measured here include the memory system of the board, as copapy programs of
this size do in real-time tasks.

Usage:
    python tests/benchmark_boards.py PORT[:DEVICE] ...  measure boards and merge the results into RESULTS,
                                                        DEVICE as in copapy.devices (required for UART runners,
                                                        e.g. COM16:esp32p4)
    python tests/benchmark_boards.py sizes              code and data size of the cases per board (no board needed)
    python tests/benchmark_boards.py plot               chart and markdown table from RESULTS
"""
import datetime
import json
import os
import statistics
import subprocess
import sys
from typing import Any, Callable, NamedTuple

import numpy as np

import copapy as cp
from copapy import _binwrite as binw
from copapy._basic_types import stencil_db_from_package
from copapy._tasks import _TaskTarget

RESULTS = 'docs/source/media/benchmark_boards.json'
WARMUP = 3  # Jobs run before measuring, not recorded
REPEATS = 25  # Measured jobs per case
RTOL = ATOL = 1e-4  # Tolerance of the results compared with the host (sin and cos of CMSIS-DSP: 5e-5)


class Board(NamedTuple):
    """Board of a runner (key: board name reported by the runner)

    Attributes:
        label: Name in the chart
        cpu: Processor
        cpu_hz: CPU clock of the runner firmware
        icache: L1 instruction cache in bytes for the heap of the runner (0: not cached)
        dcache: L1 data cache in bytes for the heap of the runner (0: not cached)
        device: Device description in copapy.devices
    """
    label: str
    cpu: str
    cpu_hz: float
    icache: int
    dcache: int
    device: str


BOARDS = {
    # Heap in OCRAM2, cached by the L1 caches of the Cortex-M7
    'teensy41': Board('Teensy 4.1', 'NXP i.MX RT1062 (Cortex-M7)', 600e6, 32768, 32768, 'teensy41'),
    # Heap in the SRAM, which is not cached (the cache of the RP2350 is only for the XIP flash)
    'rpi_pico2': Board('Raspberry Pi Pico 2', 'RP2350 (Cortex-M33)', 150e6, 0, 0, 'rpi_pico2'),
    # Heap in the HP L2MEM, accessed by the HP core over its L1 caches
    'esp32p4x_function_ev_board': Board('ESP32-P4', 'ESP32-P4 HP core (RV32IMAFC)', 400e6, 16384, 65536, 'esp32p4'),
}
REFERENCE_BOARD = 'rpi_pico2'  # Speed 1 in the chart


def _rand(rng: np.random.Generator, *shape: int) -> list[Any]:
    values: list[Any] = rng.uniform(-1.0, 1.0, shape).astype(np.float32).tolist()
    return values


def scalar_arith(n: int) -> Any:
    # The term of tests/benchmark.py with scalar stencils
    v1 = cp.vector((cp.value(float(v)) for v in range(n)), packed=False)
    v2 = cp.vector((cp.value(5.0) for _ in range(n)), packed=False)
    return sum((v1 + i) @ v2 for i in range(10))


def scalar_control(n: int) -> Any:
    # Independent controllers: comparisons, clamping, selection and division
    outputs = []
    for k in range(n):
        ref, meas, integral = cp.value(0.01 * k), cp.value(0.004 * k), cp.value(0.1)
        err = ref - meas
        u = cp.clamp(2.5 * err + 0.8 * integral, -1.0, 1.0)
        outputs.append(cp.iif(cp.abs(err) > 0.05, u, 0.0) / (1.0 + cp.abs(meas)))
    return outputs


def scalar_trig(n: int) -> Any:
    # Forward kinematics of two-link arms: sin, cos and sqrt (auxiliary functions)
    outputs = []
    for k in range(n):
        a, b = cp.value(0.01 * k), cp.value(0.02 * k)
        x = 0.4 * cp.cos(a) + 0.3 * cp.cos(a + b)
        y = 0.4 * cp.sin(a) + 0.3 * cp.sin(a + b)
        outputs.append(cp.sqrt(x * x + y * y))
    return outputs


def array_arith(n: int) -> Any:
    # The term of tests/benchmark.py with array stencils
    v1 = cp.array([float(v) for v in range(n)])
    v2 = cp.array([5.0] * n)
    return sum((v1 + i) @ v2 for i in range(10))


def matvec(n: int) -> Any:
    rng = np.random.default_rng(0)
    return cp.array(_rand(rng, n, n)) @ cp.array(_rand(rng, n))


def matmul(n: int) -> Any:
    rng = np.random.default_rng(0)
    return cp.array(_rand(rng, n, n)) @ cp.array(_rand(rng, n, n))


def array_math(n: int) -> Any:
    x = cp.array(np.linspace(-3.0, 3.0, n, dtype=np.float32).tolist())
    return cp.sin(x) * cp.sqrt(cp.abs(x))


class Case(NamedTuple):
    build: Callable[[int], Any]
    n: int
    description: str


# Sizes: larger than the L1 caches of all boards (code > 2.5 x 32 KiB or data > 2 x 64 KiB,
# see "sizes"), smallest heap: 256 KiB on the ESP32-P4
CASES = {
    'scalar_arith': Case(scalar_arith, 120, 'sum((v1 + i) @ v2 for i in range(10)), 120 scalar values per vector'),
    'scalar_control': Case(scalar_control, 250, '250 controllers: clamp, iif, abs and division'),
    'scalar_trig': Case(scalar_trig, 250, '250 two-link arms: sin, cos and sqrt'),
    'array_arith': Case(array_arith, 3072, 'sum((v1 + i) @ v2 for i in range(10)), arrays of 3072 elements'),
    'matvec': Case(matvec, 180, '180 x 180 matrix times vector'),
    'matmul': Case(matmul, 100, '100 x 100 matrix product'),
    'array_math': Case(array_math, 6144, 'sin(x) * sqrt(abs(x)), array of 6144 elements'),
}


def stream_sizes(dw: binw.data_writer) -> dict[str, int]:
    """Code and data memory allocated by a command stream"""
    sizes = {'code_size': 0, 'data_size': 0}
    items = dw._data  # pyright: ignore[reportPrivateUsage]
    for k, (kind, _, info) in enumerate(items):
        if kind == 'COM' and info in ('ALLOCATE_CODE', 'ALLOCATE_DATA'):
            sizes['code_size' if info == 'ALLOCATE_CODE' else 'data_size'] = int(items[k + 1][2])  # type: ignore[call-overload]
    return sizes


def deploy_recording_sizes(tg: _TaskTarget, outputs: Any) -> dict[str, int]:
    """Deploys the outputs as one task without period, returns the code and data size"""
    sizes: dict[str, int] = {}
    send = tg._send  # pyright: ignore[reportPrivateUsage]

    def recording_send(dw: binw.data_writer) -> None:
        sizes.update(stream_sizes(dw))
        send(dw)

    tg._send = recording_send  # type: ignore[method-assign]
    try:
        tg.deploy(outputs)
    finally:
        del tg._send
    return sizes


class _CompileOnlyTarget(_TaskTarget):
    """Target that only compiles, for the sizes of the cases on a board"""
    def __init__(self, arch: str) -> None:
        self.sdb = stencil_db_from_package(arch, 'O3')
        self._values = {}
        self._init_tasks(1e-4)

    def _send(self, dw: binw.data_writer) -> None:
        pass


def exceeds_cache(board: Board, sizes: dict[str, int]) -> bool:
    return sizes['code_size'] > board.icache or sizes['data_size'] > board.dcache


def print_sizes() -> None:
    for name, case in CASES.items():
        outputs = case.build(case.n)
        print(f"{name} ({case.description})")
        for board in BOARDS.values():
            sizes = deploy_recording_sizes(_CompileOnlyTarget(getattr(cp.devices, board.device).arch), outputs)
            print(f"  {board.label:20} code {sizes['code_size'] / 1024:6.1f} KiB, data {sizes['data_size'] / 1024:6.1f} KiB"
                  f"{'' if exceeds_cache(board, sizes) else '  << fits in the caches'}")


def as_array(result: Any) -> 'np.ndarray[Any, Any]':
    return np.asarray(result, dtype=np.float64).ravel()


def git_commit() -> str:
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], capture_output=True, text=True).stdout.strip()
        return commit + ('-dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return ''


def measure_board(port: str, device: cp.devices.Device | None) -> tuple[str, dict[str, Any]]:
    """Runs all cases on a board, returns its board name and results"""
    with cp.SerialTarget(port, device) as tg:
        name = tg.device.name
        if name not in BOARDS:
            raise ValueError(f"Board {name} is not in BOARDS (CPU clock and caches needed)")
        board = BOARDS[name]
        protocol = "%d.%d" % tg.runner_info.protocol
        print(f"{board.label} on {port}: {tg.device.arch}, protocol {protocol}")

        cases: dict[str, Any] = {}
        for case_name, case in CASES.items():
            outputs = case.build(case.n)
            sizes = deploy_recording_sizes(tg, outputs)
            if not exceeds_cache(board, sizes):
                print(f"  Warning: {case_name} fits in the caches of the {board.label}")
            for _ in range(WARMUP):
                tg.exec()
            times = []
            for _ in range(REPEATS):
                tg.exec()
                times.append(tg.stats()['exec_time'])
            result = as_array(tg.read_value(outputs))

            local = cp.LocalTarget()
            local.deploy(outputs)
            local.exec()
            expected = as_array(local.read_value(outputs))
            if not np.allclose(result, expected, rtol=RTOL, atol=ATOL):
                worst = int(np.argmax(np.abs(result - expected)))
                raise AssertionError(f"{case_name} on the {board.label}: result {result[worst]} at index {worst}, "
                                     f"expected {expected[worst]}")

            median = statistics.median(times)
            print(f"  {case_name:15} {median * 1e6:10.1f} us  (min {min(times) * 1e6:.1f}, max {max(times) * 1e6:.1f}, "
                  f"{median * board.cpu_hz / 1e3:.0f} kcycles)  code {sizes['code_size'] / 1024:.1f} KiB, "
                  f"data {sizes['data_size'] / 1024:.1f} KiB")
            cases[case_name] = {'n': case.n, **sizes, 'times': times}

    return name, {'label': board.label, 'cpu': board.cpu, 'cpu_hz': board.cpu_hz, 'arch': tg.device.arch,
                  'icache': board.icache, 'dcache': board.dcache,
                  'protocol': protocol,
                  'date': datetime.date.today().isoformat(), 'copapy': cp.__version__, 'commit': git_commit(),
                  'cases': cases}


def load_results(path: str = RESULTS) -> dict[str, Any]:
    if not os.path.isfile(path):
        return {'boards': {}}
    with open(path) as f:
        results: dict[str, Any] = json.load(f)
    return results


def save_results(results: dict[str, Any], path: str = RESULTS) -> None:
    results['cases'] = {name: case.description for name, case in CASES.items()}
    with open(path, 'w') as f:
        json.dump(results, f, indent=1)


def markdown_table(results: dict[str, Any]) -> str:
    """Median time per job in us of each case (rows) on each board (columns)"""
    boards = [results['boards'][key] for key in BOARDS if key in results['boards']]
    lines = ['| Case | ' + ' | '.join(b['label'] for b in boards) + ' |',
             '|---|' + '---:|' * len(boards)]
    for name in CASES:
        cells = [f"{statistics.median(b['cases'][name]['times']) * 1e6:,.1f} µs" if name in b['cases'] else '-'
                 for b in boards]
        lines.append(f"| `{name}` | " + ' | '.join(cells) + ' |')
    lines.append('| CPU clock | ' + ' | '.join(f"{b['cpu_hz'] / 1e6:.0f} MHz" for b in boards) + ' |')
    return '\n'.join(lines)


# Color of each board in BOARDS order (light, dark mode), a color-blind safe categorical
# palette: a board keeps its color whichever boards are in the chart
BOARD_COLORS = [('#257de0', '#338ced'), ('#f47230', '#e76624'), ('#00b894', '#00a888')]


def plot_results(results: dict[str, Any], path: str = RESULTS.replace('.json', '.svg')) -> None:
    """Grouped bars: speed of each board relative to REFERENCE_BOARD (median time per job)"""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from benchmark import save_svg_with_theme_styles

    boards = results['boards']
    keys = [key for key in BOARDS if key in boards]
    assert len(BOARDS) <= len(BOARD_COLORS), "A color is required for each board"
    ref = boards[REFERENCE_BOARD if REFERENCE_BOARD in boards else keys[0]]
    names = [n for n in CASES if n in ref['cases']]

    mpl.rcParams['svg.fonttype'] = 'none'
    fig, ax = plt.subplots(figsize=(6, 0.55 * len(names) + 1.2), layout='constrained')
    bar = 0.8 / len(keys)
    css = ''
    for b, key in enumerate(keys):
        board = boards[key]
        light, dark = BOARD_COLORS[list(BOARDS).index(key)]
        speeds = [statistics.median(ref['cases'][n]['times']) / statistics.median(board['cases'][n]['times'])
                  if n in board['cases'] else 0.0 for n in names]
        ys = [i + (b - (len(keys) - 1) / 2) * bar for i in range(len(names))]
        bars = ax.barh(ys, speeds, height=bar * 0.85, color=light, label=board['label'])
        for k, patch in enumerate(bars.patches):
            patch.set_gid(f'board_{b}_{k}')
        css += (f'[id^="board_{b}_"] path {{ stroke: none !important; fill: {light} !important; }}\n'
                f'@media (prefers-color-scheme: dark) {{ [id^="board_{b}_"] path {{ fill: {dark} !important; }} }}\n')

    line = ax.axvline(1.0, linewidth=1, color='#8c8c8c', zorder=0)
    line.set_gid('reference_line')
    css += '#reference_line path { stroke: #8c8c8c !important; }\n'
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel(f"Speed relative to the {ref['label']} (median time per job)")
    ax.set_xlim(left=0)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    legend = fig.legend(frameon=False, loc='outside upper center', ncol=len(keys), handlelength=1.2, columnspacing=1.5)
    for b, handle in enumerate(legend.legend_handles):
        assert handle is not None
        handle.set_gid(f'board_{b}_legend')

    save_svg_with_theme_styles(plt, path, css)
    print(f"Chart saved: {path}")


def main(args: list[str]) -> None:
    if args == ['sizes']:
        print_sizes()
    elif args == ['plot']:
        results = load_results()
        plot_results(results)
        print(markdown_table(results))
    elif args:
        results = load_results()
        for arg in args:
            port, _, device_name = arg.partition(':')
            device = getattr(cp.devices, device_name) if device_name else None
            name, board_results = measure_board(port, device)
            results['boards'][name] = board_results
            save_results(results)
        print(markdown_table(results))
    else:
        print(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
