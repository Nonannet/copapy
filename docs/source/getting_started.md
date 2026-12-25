# Getting started

## Install copapy

```bash
pip install copapy pyserial
```

The connection to a board (`cp.SerialTarget`) requires pyserial.

## Download the firmware

The CI builds the firmware for every release: [GitHub](https://github.com/Nonannet/copapy/releases):

| Board | Firmware file |
|---|---|
| Teensy 4.1 | `coparun-zephyr-teensy41.hex` |
| Raspberry Pi Pico 2 | `coparun-zephyr-rpi_pico2_rp2350a_m33_0.uf2` |
| ESP32-P4 | `coparun-zephyr-esp32p4x_function_ev_board_esp32p4_hpcore.bin` |

Use the firmware of the release that matches the installed copapy version (`python -c "import copapy; print(copapy.__version__)"`). If the runner uses another protocol version, `cp.SerialTarget` refuses the connection and names the release to flash.

## Flash the firmware

### Teensy 4.1

The Teensy is flashed with the [Teensy Loader](https://www.pjrc.com/teensy/loader.html):

1. Connect the Teensy over USB and start the Teensy Loader.
2. Open the firmware with *File → Open HEX File*.
3. Press the button on the Teensy. The loader writes the firmware and restarts the board (with *Auto* mode off: click *Program*, then *Reboot*).

Alternatively, use [teensy_loader_cli](https://github.com/PaulStoffregen/teensy_loader_cli) on the command line. Press the button when it waits for the device:

```bash
teensy_loader_cli --mcu=TEENSY41 -w -v coparun-zephyr-teensy41.hex
```

On Linux, both tools need the [udev rules for the Teensy](https://www.pjrc.com/teensy/00-teensy.rules).

### Raspberry Pi Pico 2

1. Hold the BOOTSEL button while connecting the Pico 2 over USB. It appears as a USB drive named `RP2350`.
2. Copy `coparun-zephyr-rpi_pico2_rp2350a_m33_0.uf2` to the drive. The Pico 2 writes the firmware and restarts with the runner; the drive disappears.

### ESP32-P4

The ESP32-P4 is flashed with esptool over the USB-UART port of the board, the port that also connects the runner to the host:

```bash
pip install esptool
python -m esptool --chip esp32p4 -p COM16 -b 921600 write-flash --flash-mode dio --flash-freq 80m 0x2000 coparun-zephyr-esp32p4x_function_ev_board_esp32p4_hpcore.bin
```

Replace `COM16` with the serial port of the board (e.g. `/dev/ttyACM0` on Linux). The image is written to address `0x2000`, not `0x0`. esptool puts the chip into download mode, writes the firmware and resets the chip, which then starts the runner. If esptool can't connect, hold BOOT, press and release RESET, release BOOT and run the command again. Press RESET after flashing if the runner doesn't start.

The firmware requires chip revision v3.x (Zephyr board `esp32p4x_function_ev_board`). esptool prints the revision when it connects.

## Connect to the board

After flashing, the Teensy 4.1 and the Pico 2 appear as USB serial ports with the USB id `2FE3:0004` of the runner. `cp.devices.scan()` lists the runners on these ports:

```python
import copapy as cp

for info in cp.devices.scan():
    print(info.port, info.board, info.arch)
```

```
COM11 teensy41 armv7mthumb_fpv5
COM3 rpi_pico2 armv8mthumb
```

`cp.SerialTarget` connects to a runner. It finds the port of a Teensy 4.1 or a Pico 2 by its USB id; the device description selects the board if several runners are connected. The USB-UART bridge of the ESP32-P4 doesn't have this USB id, so its port must be provided, together with `cp.devices.esp32p4`, which sets the baud rate:

```python
tg = cp.SerialTarget(device=cp.devices.teensy41)   # Teensy 4.1
tg = cp.SerialTarget(device=cp.devices.rpi_pico2)  # Raspberry Pi Pico 2
tg = cp.SerialTarget('COM16', cp.devices.esp32p4)  # ESP32-P4
```

On Linux, access to serial ports requires membership in the group `dialout` on most distributions.

## First program

This program runs a low-pass filter on the board every millisecond, while the host changes its input and reads its output. It works on all three boards:

```python
import time
import copapy as cp

tg = cp.SerialTarget(device=cp.devices.teensy41)  # or one of the other boards, see above

setpoint = cp.value(0.0)  # input, written by the host
smoothed = cp.feedback(lambda y: y + 0.01 * (setpoint - y), init=0.0)  # low-pass filter

task = cp.Task(smoothed, period=1e-3)  # released every millisecond
tg.deploy(task)  # compile for the board and load the code
tg.run()         # start the real-time execution on the board

tg.write_value(setpoint, 1.0)
for _ in range(5):
    time.sleep(0.1)
    print(f"smoothed: {tg.read_value(smoothed):.3f}")

tg.stop()
stats = tg.stats(task)
print(f"Jobs run: {stats['runs']}, overruns: {stats['overruns']}, "
      f"max. CPU time per job: {stats['exec_time_max'] * 1e6:.1f} µs")
tg.close()
```

Output on a Teensy 4.1:

```
smoothed: 0.634
smoothed: 0.867
smoothed: 0.951
smoothed: 0.982
smoothed: 0.994
Jobs run: 506, overruns: 0, max. CPU time per job: 2.6 µs
```

- `cp.value(0.0)` is an input of the program. The host writes it with `write_value`, also while the tasks are running.
- `cp.feedback` passes the result of the previous run of the task to the function: here a first-order low-pass filter with a time constant of about 100 ms at a period of 1 ms. Its state is kept in the memory of the task on the board.
- `cp.Task(..., period=1e-3)` releases the task every millisecond. `deploy` compiles the task for the architecture of the board and loads it, `run` starts the real-time execution. A task reads its inputs at its release and publishes its outputs at the end of its period.
- `read_value` reads the current output from the board. After 100 ms the output has reached about 63 % of the step, as expected for the time constant: the filter runs on the board in real time, independent of the host.
- `stats` returns the number of jobs and their timing on the board; `run` resets these statistics.
- `close` closes the serial port. Tasks that are still running keep running on the board, so stop them first.

## Blink the LED

The Teensy 4.1 and the Pico 2 have an I/O channel `led` for the LED of the board. This program blinks it at 1 Hz, then at 5 Hz:

```python
import time
import copapy as cp

tg = cp.SerialTarget(device=cp.devices.teensy41)  # or cp.devices.rpi_pico2

half_period = cp.value(500)  # in ms, written by the host while running
count = cp.feedback(lambda n: (n + 1) % (2 * half_period), init=0)
led = count < half_period
tg.bind(led, tg.io.gpio('led'))

blink = cp.Task(led, period=1e-3)
tg.deploy(blink)
tg.run()
time.sleep(5)                     # blinks at 1 Hz
tg.write_value(half_period, 100)  # now at 5 Hz
time.sleep(5)
tg.stop()
tg.close()
```

`tg.bind` connects a value to an I/O channel. A value computed by a task, like `led`, writes the output channel each time the task publishes its outputs; it must be an output of the task. A copapy value (an input such as `cp.value(0)`) bound to an input channel reads the channel at each release of the task. Bindings take effect with the next `deploy`, which replaces the tasks deployed before.

## I/O channels

`print(tg.io)` lists the I/O channels of the connected board. Values of GPIO channels are `bool`, values of PWM outputs are a `float` duty cycle from 0 to 1, encoders give an `int` position count and ADC channels the `int` raw conversion result.

Teensy 4.1:

| Channel | Kind | Pin |
|---|---|---|
| `led` | GPIO output | 13 (LED) |
| `d10`, `d11`, `d12` | GPIO output | 10, 11, 12 |
| `d24`, `d25` | GPIO input, pull-up | 24, 25 |
| `pwm2`, `pwm3` | PWM output, 20 kHz | 2, 3 |
| `enc0` | Quadrature encoder | A: 8, B: 7 |
| `a0`, `a1` | ADC | 14, 15 |

Raspberry Pi Pico 2:

| Channel | Kind | Pin |
|---|---|---|
| `led` | GPIO output | GP25 (LED) |
| `gp16`, `gp17` | GPIO output | GP16, GP17 |
| `gp20`, `gp21` | GPIO input, pull-up | GP20, GP21 |
| `pwm14`, `pwm15` | PWM output, 20 kHz | GP14, GP15 |
| `a0`, `a1`, `a2` | ADC | GP26, GP27, GP28 |

The ESP32-P4 firmware has no I/O channels yet. The log output of Zephyr is available on a UART at 115200 baud: pins 0 and 1 on the Teensy 4.1, GP0 and GP1 on the Pico 2.

## Run without a board

`cp.LocalTarget` runs the tasks on the host in simulated time. `step` runs them up to a given time instead of `run` and `sleep`:

```python
import copapy as cp

tg = cp.LocalTarget(tick=1e-3)

setpoint = cp.value(0.0)
smoothed = cp.feedback(lambda y: y + 0.01 * (setpoint - y), init=0.0)

task = cp.Task(smoothed, period=1e-3)
tg.deploy(task)

tg.write_value(setpoint, 1.0)
tg.step(0.1)  # 100 runs in simulated time
print(f"smoothed: {tg.read_value(smoothed):.3f}")  # 0.634
```

## Next steps

- [Examples](examples.md): sensor fusion, inverse kinematics and a position controller with an encoder and a PWM output on the Teensy 4.1.
- [Board benchmark](benchmark_boards.md): compute speed of the three boards.
- [How it works](compiler.md) and the [runner transfer protocol](runner_transfer.md).
- To build the firmware yourself, see `tools/build_zephyr.sh` and the [developer guide](repo.md).
