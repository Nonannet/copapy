"""Descriptions of the devices copapy programs can be deployed to with
SerialTarget"""
from types import SimpleNamespace as _SimpleNamespace


class Device():
    """Device running the Zephyr runner (targets/zephyr)

    Attributes:
        name: Name of the device (board name of Zephyr)
        arch: Architecture of the stencils
        tick: Tick of the real-time execution in seconds, the periods of the
            tasks must be multiples of it (CONFIG_SYS_CLOCK_TICKS_PER_SEC)
        frame_size: Maximum size of the command stream in a frame
            (CONFIG_COPARUN_MAX_FRAME_SIZE)
        usb_id: USB vendor and product id for finding the serial port
        mem: Memory regions by name as attributes
    """
    def __init__(self, name: str, arch: str, tick: float = 1e-4, frame_size: int = 4096,
                 usb_id: tuple[int, int] | None = None) -> None:
        self.name = name
        self.arch = arch
        self.tick = tick
        self.frame_size = frame_size
        self.usb_id = usb_id

    def __repr__(self) -> str:
        return f"Device({self.name})"


# Teensy 4.1 (NXP i.MX RT1062, Cortex-M7), runner on its USB serial port
teensy41 = Device('teensy41', 'armv7mthumb_fpv5', usb_id=(0x2FE3, 0x0004))

# ESP32-P4 (chip revision v3.x) HP core, RV32IMAFC with single precision FPU,
# runner on UART0. The board connects UART0 over a generic USB-UART bridge
# (e.g. CH343), the port must be specified.
esp32p4 = Device('esp32p4x_function_ev_board', 'riscv32imafc')

# Arm MPS2 board with Cortex-M7, used in qemu (qemu-system-arm -M mps2-an500)
mps2_an500 = Device('mps2_an500', 'armv7mthumb_fpv5')
