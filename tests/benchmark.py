import copapy as cp
import time
import json
import os
import subprocess
import sys
from typing import Any
import numpy as np
try:
    from numpy._core._multiarray_umath import __cpu_features__
except ImportError:  # NumPy < 2
    from numpy.core._multiarray_umath import __cpu_features__

CPU_SIMD_FEATURES = "SSE SSE2 SSE3 SSSE3 SSE41 SSE42 AVX AVX2 AVX512F FMA3"

# Benchmark variants in plot order with color (categorical slots 1-4) and marker
VARIANTS = {
    'NumPy': ('#eb6834', 's'),
    'Copapy scalar': ('#2a78d6', 'o'),
    'Copapy packed': ('#1baf7a', '^'),
    'Copapy jit': ('#eda100', 'D'),
}


def _timed(func, iter_size: int) -> float:
    """Elapsed time for iter_size calls of func"""
    func()  # Warm up
    time.sleep(0.05)
    t0 = time.perf_counter()
    for _ in range(iter_size):
        func()
    return time.perf_counter() - t0


def cp_vs_python(path: str):
    os.environ.get("NPY_DISABLE_CPU_FEATURES")
    cpu_f = CPU_SIMD_FEATURES.split(' ')
    print('\n'.join(f"> {k}: {v}" for k, v in __cpu_features__.items() if k in cpu_f))
    print(f"> NumPy {np.__version__}, Copapy {cp.__version__}")

    results: list[dict[str, str | float | int]] = []
    sum_size = 10
    iter_size = 30000

    def add(benchmark: str, elapsed: float, v_size: int) -> None:
        results.append({'benchmark': benchmark, 'iter_size': iter_size, 'elapsed_time': elapsed,
                        'sum_size': sum_size, 'v_size': v_size})

    @cp.jit
    def calculation(v1, v2):
        return sum((v1 + i) @ v2 for i in range(sum_size))

    for _ in range(15):
        for v_size in [10, 30, 60] + list(range(100, 600, 100)):
            timings: list[float] = []

            # Copapy with one stencil per element (packed=False) and with array stencils (packed=True)
            for packed in (False, True):
                v1 = cp.vector((cp.value(float(v)) for v in range(v_size)), packed=packed)
                v2 = cp.vector((cp.value(5.0) for _ in range(v_size)), packed=packed)
                v3 = sum((v1 + i) @ v2 for i in range(sum_size))

                tg = cp.Target()
                tg.compile(v3)
                timings.append(_timed(tg.run, iter_size))
                add('Copapy packed' if packed else 'Copapy scalar', timings[-1], v_size)

            a1 = np.array(list(range(v_size)), dtype=np.float32)
            a2 = np.array([5] * v_size, dtype=np.float32)
            i = np.array(list(range(sum_size)), dtype=np.float32).reshape([sum_size, 1])

            # NumPy with the sum loop vectorized
            timings.append(_timed(lambda: np.sum((a1 + i) @ a2), iter_size))
            add('NumPy', timings[-1], v_size)

            # Copapy jit, including transfer of the NumPy arrays and the result
            timings.append(_timed(lambda: calculation(a1, a2), iter_size))
            add('Copapy jit', timings[-1], v_size)

            print(v_size, ', '.join(f"{t / iter_size * 1e6:.2f} us" for t in timings))

    with open(path, 'w') as f:
        json.dump(results, f)


def cp_vs_python_sparse(path: str = 'benchmark_results_001_sparse.json'):
    results: list[dict[str, str | float | int]] = []

    for _ in range(7):
        for v_size in [8, 8, 16, 20, 24, 32]:

            n_ones = int((v_size ** 2) * 0.5)
            n_zeros = (v_size ** 2) - n_ones
            mask = np.array([1] * n_ones + [0] * n_zeros).reshape((v_size, v_size))
            np.random.shuffle(mask)

            sum_size = 10
            #v_size = 400
            iter_size = 3000

            v1 = cp.vector(cp.value(float(v)) for v in range(v_size))
            v2 = cp.vector(cp.value(float(v)) for v in [5]*v_size)

            test = cp.vector(np.linspace(0, 1, v_size))

            assert False, test * v2

            v3 = sum(((cp.diagonal(v1) + i) * cp.matrix(mask)) @ v2 for i in range(sum_size))

            tg = cp.Target()
            tg.compile(v3)

            time.sleep(0.1)
            t0 = time.perf_counter()
            for _ in range(iter_size):
                tg.run()
            elapsed_cp = time.perf_counter() - t0

            #print(f"Copapy: {elapsed_cp:.4f} s")
            results.append({'benchmark': 'Copapy', 'iter_size': iter_size, 'elapsed_time': elapsed_cp, 'sum_size': sum_size, 'v_size': v_size})


            v1 = cp.vector(float(v) for v in range(v_size))
            v2 = cp.vector(float(v) for v in [5]*v_size)

            time.sleep(0.1)
            t0 = time.perf_counter()
            for _ in range(iter_size//1000):
                v3 = sum(((cp.diagonal(v1) + i) * cp.matrix(mask)) @ v2 for i in range(sum_size))

            elapsed_python = time.perf_counter() - t0

            #print(f"Python: {elapsed_python:.4f} s")
            results.append({'benchmark': 'Python','iter_size': iter_size//10, 'elapsed_time': elapsed_python, 'sum_size': sum_size, 'v_size': v_size})

            v1 = np.array(list(range(v_size)), dtype=np.float32)
            v2 = np.array([5]*v_size, dtype=np.float32)
            i_arr = np.array(list(range(sum_size)), dtype=np.int32).reshape([sum_size, 1, 1])
            tmp1 = v1 * np.eye(v_size) + i_arr

            time.sleep(0.1)
            t0 = time.perf_counter()
            for _ in range(iter_size):
                v3 = np.sum(((tmp1) * mask) @ v2)

            elapsed_np = time.perf_counter() - t0

            #print(f"Numpy 2: {elapsed_np2:.4f} s")
            results.append({'benchmark': 'NumPy', 'iter_size': iter_size, 'elapsed_time': elapsed_np, 'sum_size': sum_size, 'v_size': v_size})


            print(f"{v_size} {elapsed_cp}, {elapsed_python}, {elapsed_np}")

    with open(path, 'w') as f:
        json.dump(results, f)


def plot_results(path: str):
    import json
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict
    import matplotlib as mpl

    # Load the benchmark results
    with open(path, 'r') as f:
        results = json.load(f)

    # Group data by benchmark and v_size, then calculate medians
    data_by_benchmark = defaultdict(lambda: defaultdict(list))

    for entry in results:
        benchmark = entry['benchmark']
        v_size = entry['v_size']
        elapsed_time = entry['elapsed_time']
        data_by_benchmark[benchmark][v_size].append(elapsed_time)
        data_by_benchmark[benchmark]['iter_size'] = entry['iter_size']

    # Calculate medians
    medians_by_benchmark = {}
    for benchmark, v_sizes in data_by_benchmark.items():
        medians_by_benchmark[benchmark] = {
            v_size: np.median(times)
            for v_size, times in v_sizes.items() if v_size != 'iter_size'
        }

    # Create the plot
    plt.figure(figsize=(6, 4))

    series_css = ''
    for n, (benchmark, (color, marker)) in enumerate(VARIANTS.items()):
        if benchmark in medians_by_benchmark:
            v_sizes = sorted(medians_by_benchmark[benchmark].keys())
            iter_size = data_by_benchmark[benchmark]['iter_size']
            # Time per iteration in microseconds
            elapsed_times = [medians_by_benchmark[benchmark][v] / iter_size * 1e6 for v in v_sizes]
            plt.plot(v_sizes, elapsed_times, marker=marker, color=color, label=benchmark,
                     markersize=6, markeredgewidth=0, linewidth=2, gid=f'series_{n}')
            # Series keep their color with the theme styles
            series_css += f'#series_{n} path {{ stroke: {color} !important; }}\n'

    plt.xlabel('Vector Size (v_size)')
    plt.ylabel('Time per iteration (µs)')
    legend = plt.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    for handle, line in zip(legend.legend_handles, plt.gca().get_lines()):
        handle.set_gid(line.get_gid())
    plt.ylim(bottom=0)
    plt.tight_layout()

    mpl.rcParams['svg.fonttype'] = 'none'
    save_svg_with_theme_styles(plt, path.replace('.json', '') + '.svg', series_css)
    print("Plot saved")


def save_svg_with_theme_styles(pyplot_obj: Any, path: str, extra_css: str = '') -> None:
    import io
    import re
    """
    Takes a pyplot object (typically `plt`) or a figure, captures its SVG output,
    injects theme-based CSS, and writes to disk.
    """

    # --- Step 1: Capture SVG to memory ---
    buf = io.StringIO()

    # pyplot_obj can be a module (plt) or a Figure instance
    if hasattr(pyplot_obj, "gcf"):
        fig = pyplot_obj.gcf()
    else:
        fig = pyplot_obj

    fig.savefig(buf, format="svg", dpi=150, transparent=True)
    svg_data = buf.getvalue()
    buf.close()

    # --- Step 2: Theme CSS to inject ---
    theme_css = """
    <style type="text/css">
    @media (prefers-color-scheme: dark) {
        path {
            stroke: #EEEEEE !important;
        }
        text {
            fill: #EEEEEE !important;
        }
        #patch_1 path {
            fill: #14141400 !important;
        }
    }
    @media (prefers-color-scheme: light) {
        path {
            stroke: #141414 !important;
        }
        text {
            fill: #141414 !important;
        }
        #patch_1 path {
            fill: #FFFFFF00 !important;
        }
    }
    #patch_1 path {
        stroke: none !important;
    }
    """ + extra_css + """
    </style>
    """

    # --- Step 3: Inject CSS right after <svg ...> tag ---
    # Find the first > after the <svg ...> opening tag
    modified_svg = re.sub(
        r"(<svg[^>]*>)",
        r"\1\n" + theme_css,
        svg_data,
        count=1
    )

    # --- Step 4: Write final output to disk ---
    with open(path, "w", encoding="utf-8") as f:
        f.write(modified_svg)


if __name__ == "__main__":
    path1 = 'docs/source/media/benchmark_results_001.json'
    path2 = 'docs/source/media/benchmark_results_001_sparse.json'

    if 'no_simd' in sys.argv[1:]:
        os.environ["NPY_DISABLE_CPU_FEATURES"] = CPU_SIMD_FEATURES
        subprocess.run([sys.executable, "tests/benchmark.py"])
    elif 'plot' in sys.argv[1:]:
        plot_results(path1)
        #plot_results(path2)
    else:
        cp_vs_python(path1)
        plot_results(path1)

        #cp_vs_python_sparse(path2)
        #plot_results(path2)
