# Board benchmark

Compute speed of the boards supported by the Zephyr runner, measured with `tests/benchmark_boards.py`. Every case is one job of a copapy program, executed and timed on the board.

![Speed of the boards relative to the Raspberry Pi Pico 2](media/benchmark_boards.svg)

## Results

Median CPU time of one job:

| Case | Teensy 4.1 | Raspberry Pi Pico 2 | ESP32-P4 |
|---|---:|---:|---:|
| `scalar_arith` | 62.3 µs | 222.3 µs | 222.8 µs |
| `scalar_control` | 71.8 µs | 250.0 µs | 224.6 µs |
| `scalar_trig` | 200.4 µs | 674.7 µs | 613.8 µs |
| `array_arith` | 584.9 µs | 2,308.6 µs | 833.3 µs |
| `matvec` | 353.0 µs | 1,467.3 µs | 372.7 µs |
| `matmul` | 12,689.1 µs | 49,862.1 µs | 18,993.4 µs |
| `array_math` | 1,243.6 µs | 4,373.5 µs | 3,008.7 µs |
| CPU clock | 600 MHz | 150 MHz | 400 MHz |

- The Teensy 4.1 is 3.4 to 4.2 times as fast as the Pico 2 at 4 times the CPU clock. Per clock cycle, both boards are within 20 % of each other; both execute the code from memory that is read at the CPU clock (ITCM on the Teensy 4.1, SRAM on the Pico 2).
- The ESP32-P4 runs the scalar cases about as fast as the Pico 2 (1.0 to 1.1 times) and needs 2 to 2.7 times the clock cycles of the Arm boards for them. The code of these cases (126–133 KiB per job) is much larger than its 16 KiB instruction cache.
- In the array cases with arithmetic (`array_arith`, `matvec`, `matmul`) the ESP32-P4 is 2.6 to 3.9 times as fast as the Pico 2, and for the matrix-vector product nearly as fast as the Teensy 4.1. In `array_math` it is 1.45 times as fast as the Pico 2.

## Cases

The scalar cases compile every operation to its own stencil, the array cases use the array stencils (see [How it works](compiler.md)). Sizes are the code and data the runner allocates for the case:

| Case | Computation | Code (Arm) | Code (RISC-V) | Data |
|---|---|---:|---:|---:|
| `scalar_arith` | `sum((v1 + i) @ v2 for i in range(10))`, 120 scalar values per vector | 105.5 KiB | 132.7 KiB | 9.5 KiB |
| `scalar_control` | 250 controllers: `clamp`, `iif`, `abs` and division | 103.5 KiB | 129.9 KiB | 24.5 KiB |
| `scalar_trig` | 250 two-link arms: `sin`, `cos` and `sqrt` | 89.3 KiB | 126.2 KiB | 20.7 KiB |
| `array_arith` | `sum((v1 + i) @ v2 for i in range(10))`, arrays of 3072 elements | 1.4 KiB | 1.8 KiB | 132.2 KiB |
| `matvec` | 180 × 180 matrix times vector | 0.4 KiB | 0.6 KiB | 128.8 KiB |
| `matmul` | 100 × 100 matrix product | 0.3 KiB | 0.4 KiB | 156.4 KiB |
| `array_math` | `sin(x) * sqrt(abs(x))`, array of 6144 elements | 0.5 KiB | 4.3 KiB | 146.1 KiB |

## Boards

| | Teensy 4.1 | Raspberry Pi Pico 2 | ESP32-P4 |
|---|---|---|---|
| Processor | NXP i.MX RT1062 (Cortex-M7) | RP2350 (Cortex-M33) | ESP32-P4 HP core (RV32IMAFC) |
| CPU clock | 600 MHz | 150 MHz | 400 MHz |
| Stencils | `armv7mthumb_fpv5` | `armv8mthumb` | `riscv32imafc` |
| Code memory | ITCM (128 KiB), code that does not fit goes to OCRAM2 | SRAM, not cached | HP L2MEM, 16 KiB L1 instruction cache |
| Data memory | OCRAM2, 32 KiB L1 data cache | SRAM, not cached | HP L2MEM, 64 KiB L1 data cache |

Measured on 2026-12-25 with copapy 0.0.1b0.post1.dev351, runner protocol 2.0 and Zephyr 4.5.1. The firmware of the Teensy 4.1 has the code heap in the ITCM (the default since commit `b5fc023`). The raw results, with the time of every job, are in `docs/source/media/benchmark_boards.json`.

## Method

- Each case is deployed as one task without period and run with `exec`. The runner measures the CPU time of the job on the board (`exec_time` of `stats`), without the serial link and without copying inputs and outputs.
- After 3 warm-up jobs, 25 jobs are measured per case; the tables and the chart show the median.
- The results of each board are compared with the results of `cp.LocalTarget` on the host (relative and absolute tolerance 1e-4).
- Each case is larger than the L1 caches of the boards: the scalar cases in code, the array cases in data. So the measured jobs include the memory system of the board, as copapy programs of this size do in real-time tasks.

## Run the benchmark

The boards need the runner firmware (see [Getting started](getting_started.md)). The benchmark is run from the repository:

```bash
python tests/benchmark_boards.py COM11 COM3 COM16:esp32p4  # measure, merge into benchmark_boards.json
python tests/benchmark_boards.py plot                      # chart and table from the results
python tests/benchmark_boards.py sizes                     # code and data size per board, no board needed
```

The ports are the serial ports of the boards. A runner on a UART, like the ESP32-P4, needs the device name after the port (`PORT:DEVICE`, device as in `copapy.devices`).
