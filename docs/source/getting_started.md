# Getting started

## Install copapy

The connection to a board over serial/USB (`cp.SerialTarget`) requires pyserial:

```bash
pip install copapy pyserial
```

## Download and flash the firmware

The firmware runner protocol version needs to match the installed copapy package protocol version. If the runner uses a different protocol version, `cp.SerialTarget` refuses the connection and names the release to flash.

### Teensy 4.1

Download the firmware file `coparun-zephyr-teensy41.hex` from the [GitHub release page](https://github.com/Nonannet/copapy/releases).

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

Download the firmware file `coparun-zephyr-rpi_pico2_rp2350a_m33_0.uf2` from the [GitHub release page](https://github.com/Nonannet/copapy/releases).

1. Hold the BOOTSEL button while connecting the Pico 2 over USB. It appears as a USB drive named `RP2350`.
2. Copy `coparun-zephyr-rpi_pico2_rp2350a_m33_0.uf2` to the drive. The Pico 2 writes the firmware and restarts with the runner; the drive disappears.

### ESP32-P4

Download the firmware file `coparun-zephyr-esp32p4x_function_ev_board_esp32p4_hpcore.bin` from the [GitHub release page](https://github.com/Nonannet/copapy/releases).

The ESP32-P4 is flashed with esptool over the USB-UART port of the board, the port that also connects the runner to the host:

```bash
pip install esptool
python -m esptool --chip esp32p4 -p COM16 -b 921600 write-flash --flash-mode dio --flash-freq 80m 0x2000 coparun-zephyr-esp32p4x_function_ev_board_esp32p4_hpcore.bin
```

Replace `COM16` with the serial port of the board (e.g. `/dev/ttyACM0` on Linux). The image is written to address `0x2000`, not `0x0`. esptool puts the chip into download mode, writes the firmware and resets the chip, which then starts the runner. If esptool can't connect, hold BOOT, press and release RESET, release BOOT and run the command again. Press RESET after flashing if the runner doesn't start.

The firmware requires chip revision v3.x (Zephyr board `esp32p4x_function_ev_board`). esptool prints the revision when it connects. Its I/O channels are assigned for the pins of the Waveshare ESP32-P4-ETH board.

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

## Blink the LED

The Teensy 4.1 and the Pico 2 have an I/O channel `led` for the LED of the board (the ESP32-P4-ETH has none, see the I/O channels below). This program blinks it at 1 Hz, then at 5 Hz:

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

`print(tg.io)` lists the I/O channels of the connected board. Values of GPIO channels are `bool`, values of PWM outputs are a `float` duty cycle from 0 to 1, encoders give an `int` position count (4 counts per cycle of the A/B signals) and ADC channels the `int` raw conversion result (12 bit, 0 to 4095). The servo channels are PWM outputs at 50 Hz: a duty cycle of 0.05 to 0.1 gives the usual servo pulse of 1 to 2 ms.

Teensy 4.1:

| Channel | Kind | Pin |
|---|---|---|
| `led` | GPIO output | 13 (LED) |
| `d10`, `d11`, `d12`, `d30`, `d31`, `d32` | GPIO output | 10, 11, 12, 30, 31, 32 |
| `d24`, `d25`, `d28`, `d29`, `d40`, `d41` | GPIO input, pull-up | 24, 25, 28, 29, 40, 41 |
| `pwm2`, `pwm3`, `pwm4`, `pwm5` | PWM output, 20 kHz | 2, 3, 4, 5 |
| `servo6`, `servo9` | PWM output, 50 Hz | 6, 9 |
| `enc0` | Quadrature encoder | A: 8, B: 7 |
| `enc1` | Quadrature encoder | A: 36, B: 37 |
| `a0` … `a5` | ADC | 14 … 19 |

Raspberry Pi Pico 2:

| Channel | Kind | Pin |
|---|---|---|
| `led` | GPIO output | GP25 (LED) |
| `gp6` … `gp9`, `gp16` … `gp19` | GPIO output | GP6 … GP9, GP16 … GP19 |
| `gp2` … `gp5`, `gp20` … `gp22` | GPIO input, pull-up | GP2 … GP5, GP20 … GP22 |
| `pwm12` … `pwm15` | PWM output, 20 kHz | GP12 … GP15 |
| `servo10`, `servo11` | PWM output, 50 Hz | GP10, GP11 |
| `a0`, `a1`, `a2` | ADC | GP26, GP27, GP28 |

ESP32-P4 (pins of the Waveshare ESP32-P4-ETH header):

| Channel | Kind | Pin |
|---|---|---|
| `gpio6`, `gpio20` … `gpio23` | GPIO output | GPIO6, GPIO20 … GPIO23 |
| `gpio46`, `gpio47`, `gpio48`, `gpio54` | GPIO input, pull-up | GPIO46, GPIO47, GPIO48, GPIO54 |
| `pwm2` … `pwm5` | PWM output, 20 kHz | GPIO2 … GPIO5 |
| `servo26`, `servo27` | PWM output, 50 Hz | GPIO26, GPIO27 |
| `enc0` | Quadrature encoder | A: GPIO14, B: GPIO15 |
| `enc1` | Quadrature encoder | A: GPIO32, B: GPIO33 |
| `a0` … `a3` | ADC | GPIO16 … GPIO19 |

The ESP32-P4-ETH has no user LED: for the blink example, connect an LED with a series resistor to `gpio6` and bind it instead of `led`.

The log output of Zephyr is available on a UART at 115200 baud: pins 0 and 1 on the Teensy 4.1, GP0 and GP1 on the Pico 2. On the ESP32-P4 it shares UART0 with the runner.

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
