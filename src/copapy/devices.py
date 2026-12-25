"""Descriptions of the devices copapy programs can be deployed to with
SerialTarget. A SerialTarget gets the description from the runner, the
descriptions here are used to select a device and to compile for a device
without connecting to it."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._serial import RunnerInfo

# USB ids (vendor, product) of the serial ports of the runners, ports with
# these ids are searched for runners if no port is specified.
# TODO: product id of pid.codes (vendor 0x1209) for the copapy runners;
# 0x2FE3:0x0004 is the Zephyr default (CONFIG_CDC_ACM_SERIAL_VID/PID) used by
# older firmware, kept for compatibility.
USB_IDS: list[tuple[int, int]] = [(0x2FE3, 0x0004)]

# Baud rate of the serial port of a runner if the device description
# specifies none
DEFAULT_BAUDRATE = 115200


class Device():
    """Device running the Zephyr runner (targets/zephyr)

    Attributes:
        name: Board name (CONFIG_BOARD of Zephyr, without qualifiers)
        arch: Architecture of the stencils
        tick: Tick of the real-time execution in seconds, the periods of the
            tasks must be multiples of it (CONFIG_SYS_CLOCK_TICKS_PER_SEC)
        frame_size: Maximum size of the command stream in a frame
            (CONFIG_COPARUN_MAX_FRAME_SIZE)
        baudrate: Baud rate of the serial port of the runner if it is a UART
            (current-speed of the UART in the devicetree of the board), USB
            serial ports (CDC ACM) ignore it
    """
    def __init__(self, name: str, arch: str, tick: float = 1e-4, frame_size: int = 4096,
                 baudrate: int = DEFAULT_BAUDRATE) -> None:
        self.name = name
        self.arch = arch
        self.tick = tick
        self.frame_size = frame_size
        self.baudrate = baudrate

    def __repr__(self) -> str:
        return f"Device({self.name})"


def scan(timeout: float = 2.0) -> 'list[RunnerInfo]':
    """Searches runners on the serial ports with the USB ids of the runners
    (USB_IDS), requires pyserial. Ports that do not answer as a runner are
    skipped.

    Arguments:
        timeout: Time to wait for the answer of each port in seconds

    Returns:
        Descriptions of the runners found, with their port
    """
    from ._serial import scan_ports
    return [info for info, _ in scan_ports(timeout) if info is not None]


# Teensy 4.1 (NXP i.MX RT1062, Cortex-M7), runner on its USB serial port
teensy41 = Device('teensy41', 'armv7mthumb_fpv5')

# Raspberry Pi Pico 2 (RP2350, Cortex-M33 with FPv5-SP), runner on its USB
# serial port
rpi_pico2 = Device('rpi_pico2', 'armv8mthumb')

# ESP32-P4 (chip revision v3.x) HP core, RV32IMAFC with single precision FPU,
# runner on UART0 at 2 Mbaud. The board connects UART0 over a generic USB-UART
# bridge (e.g. CH343), the port must be specified.
esp32p4 = Device('esp32p4x_function_ev_board', 'riscv32imafc', baudrate=2000000)

# Arm MPS2 board with Cortex-M7, used in qemu (qemu-system-arm -M mps2-an500)
mps2_an500 = Device('mps2', 'armv7mthumb_fpv5')
