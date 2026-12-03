# Board configurations of the Zephyr runner

Zephyr picks up `<board>.conf` and `<board>.overlay` from this directory
automatically when the runner is built for that board.

| Board         | Files                                | Runner connection          |
|---------------|--------------------------------------|----------------------------|
| `mps2/an500`  | `mps2_an500.conf`                    | console UART (qemu)        |
| `teensy41`    | `teensy41.conf`, `teensy41.overlay`  | USB serial (CDC ACM)       |
| `esp32c6_devkitc/esp32c6/hpcore` | `esp32c6_devkitc_esp32c6_hpcore.conf`, `.overlay` | USB Serial/JTAG |

## Building

The runner is built in a Zephyr workspace (tested with Zephyr 4.4 and Zephyr
SDK 1.0.1) from the repository root:

```bash
source ~/zephyrproject/.venv/bin/activate   # west, cmake, ninja
export ZEPHYR_BASE=~/zephyrproject/zephyr
bash tools/build_zephyr.sh teensy41
```

This produces `build/zephyr/teensy41/zephyr/zephyr.hex` (the image to flash)
and copies the ELF file to `build/runner/coparun-zephyr-teensy41.elf`.

On WSL1, `build_zephyr.sh` turns off address space randomization for CMake.
Without that, the NXP HAL drivers are sometimes not found
(`fsl_gpc.h: No such file or directory`).

## Teensy 4.1

### Flashing

You flash the hex file with
[teensy_loader_cli](https://github.com/PaulStoffregen/teensy_loader_cli) or the
Teensy Loader GUI that comes with Teensyduino:

```bash
teensy_loader_cli --mcu=TEENSY41 -w -v build/zephyr/teensy41/zephyr/zephyr.hex
```

`-w` waits until the board is in its bootloader (HalfKay, USB ID 16C0:0478).
You can get it there in two ways:

- Press the button on the Teensy. This always works, even if the image on
  the board is broken.
- If the runner is already running, send it the control frame
  `CONTROL_BOOTLOADER` over its USB serial port. It then jumps into HalfKay
  and you don't have to touch the board:

  ```python
  import serial
  from copapy._serial import control_frame, CONTROL_BOOTLOADER
  with serial.Serial('COM11') as s:   # port of the runner, see below
      s.write(control_frame(CONTROL_BOOTLOADER))
  ```

After flashing, the Teensy reboots into the new image.

### Connections

- **Runner**: USB serial port of the Teensy, USB ID `2FE3:0004`.
  `cp.SerialTarget(device=cp.devices.teensy41)` finds the port by this ID.
- **Zephyr console** (boot messages, logs, crash dumps): LPUART6 on Teensy
  pins 0 (RX) and 1 (TX), 115200 baud. Connect a USB-UART adapter there.
  If the runner port doesn't show up after flashing, check this console
  first.

### I/O channels

`teensy41.overlay` defines the I/O channels, named after Teensy pin numbers:

| Channel      | Pin(s)            | Type                              |
|--------------|-------------------|-----------------------------------|
| `led`        | 13                | digital output (on-board LED)     |
| `d10`–`d12`  | 10, 11, 12        | digital outputs                   |
| `d24`, `d25` | 24, 25            | digital inputs with pull-up       |
| `pwm2`       | 2                 | PWM 20 kHz (FlexPWM4 SM2 A)       |
| `pwm3`       | 3                 | PWM 20 kHz (FlexPWM4 SM2 B)       |
| `enc0`       | 8 (A), 7 (B)      | quadrature decoder ENC1           |
| `a0`, `a1`   | 14, 15            | ADC1 channels 7, 8                |

Pins 0/1 are taken by the console and 22/23 are reserved for CAN.

### Memory

The MPU stays enabled because the USB driver needs it. The main RAM is
execute-never, so the runner puts its heap (where the code is loaded) into
the 512 KiB OCRAM2, which no MPU region covers.

### Running the tests on the board

```powershell
$env:COPARUN_SERIAL_PORT = 'COM11'   # port of the runner
python -m pytest tests/test_runner_zephyr.py tests/test_serial_target.py -m runner
```

## ESP32-C6 (ESP32-C6-DevKitC)

RISC-V (RV32IMAC) without FPU, so the stencils are `riscv32imac` with soft
float (built by `tools/build_riscv32imac.sh` with the RISC-V toolchain of the
Zephyr SDK). The board needs the `hal_espressif` module and `esptool`:

```bash
west update hal_espressif
pip install 'esptool>=5.0.2'
bash tools/build_zephyr.sh esp32c6_devkitc/esp32c6/hpcore
```

A `hal_espressif` checkout outside the workspace can be passed with
`-DEXTRA_ZEPHYR_MODULES=<path>` as additional argument of `build_zephyr.sh`.

### Flashing

Over the USB port of the ESP32-C6 (USB Serial/JTAG), the image is written to
address 0 (simple boot, no MCUboot). esptool resets the chip into the ROM
bootloader by itself:

```bash
esptool --chip esp32c6 -p COM12 write-flash --flash-mode dio --flash-freq 80m \
    0x0 build/zephyr/esp32c6_devkitc_esp32c6_hpcore/zephyr/zephyr.bin
```

### Connections

- **Runner**: USB Serial/JTAG of the ESP32-C6 (the "USB" connector of the
  DevKitC), USB ID `303A:1001`. All Espressif chips with this controller use
  this ID; if several are connected, specify the port.
- **Zephyr console**: UART0, the "UART" connector of the DevKitC (USB-UART
  bridge), 115200 baud.

There are no I/O channels yet.

### Memory

Code runs from the 256 KiB heap in the HP SRAM. Zephyr's PMP entries are not
locked on the ESP32-C6, so they don't restrict instruction fetch in machine
mode.

### Running the tests on the board

```powershell
$env:COPARUN_SERIAL_PORT = 'COM12'
$env:COPARUN_DEVICE = 'esp32c6'      # device in copapy.devices
python -m pytest tests/test_runner_zephyr.py tests/test_serial_target.py -m runner
```

The math functions come from picolibc (not CMSIS-DSP as on the Cortex-M7),
and a job takes much longer than on the Teensy (soft float at 160 MHz).

## mps2/an500 (qemu)

Cortex-M7 with FPU in `qemu-system-arm -M mps2-an500`. The runner shares the
console UART. The MPU is turned off because the heap is in the main RAM.
To run the tests, set `QEMU_SYSTEM_ARM` to the path of `qemu-system-arm`
(for example from the host tools of the Zephyr SDK):

```bash
bash tools/build_zephyr.sh mps2/an500
python -m pytest tests/test_runner_zephyr.py -m runner
```
