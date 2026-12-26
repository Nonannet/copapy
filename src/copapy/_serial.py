"""Target on a device running the Zephyr runner (targets/zephyr),
connected over a serial port. The command stream is sent in frames with
checksum, the runner answers with binary messages, see
docs/source/runner_transfer.md for the protocol."""
import binascii
import bisect
import itertools
import struct
from collections import deque
import zlib
from typing import Any, Iterable, NamedTuple, Protocol
from . import _binwrite as binw
from ._basic_types import stencil_db_from_package
from ._tasks import Task, _TaskTarget
from .devices import DEFAULT_BAUDRATE, USB_IDS, Device
from ._io import IoChannel, IoChannels

CONTROL_ABORT = 0
CONTROL_RESET = 1
CONTROL_BOOTLOADER = 2
CONTROL_INFO = 3

# Version of the protocol of the runner (targets/zephyr/src/protocol.h):
# runners with another major version are not supported, the minor version
# tells which additions the runner supports
PROTOCOL_MAJOR = 2
PROTOCOL_MINOR = 0

# Description of the runner (info_t), later minor versions may append fields
INFO_FIELDS = ('protocol_major', 'protocol_minor', 'tick_us', 'frame_size', 'arch', 'board')
INFO_FORMAT = '<HHII24s32s'

# Messages of the runner (targets/zephyr/src/protocol.h)
MSG_SYNC = 0xCA
MSG_READY = 0x01    # info_t
MSG_DONE = 0x02     # int8 state flag of the parser
MSG_ERROR = 0x03    # uint8 error code (ERRORS)
MSG_CONTROL = 0x04  # uint8 control code
MSG_DATA = 0x05     # part of the data of READ_MEM
MSG_TEXT = 0x06     # part of the text output
MSG_IO = 0x07       # uint16 channel, uint8 kind (IO_KINDS), name
MSG_INFO = 0x08     # info_t, answer to CONTROL_INFO

ERRORS = {1: 'timeout', 2: 'checksum', 3: 'frame too large', 4: 'unknown control code'}
_ERR_CONTROL_CODE = 4
IO_KINDS = ('gpio_in', 'gpio_out', 'pwm_out', 'encoder_in', 'adc_in')

# Frames are sent again after these errors of the runner (timeout, checksum)
_RETRY_ERRORS = (1, 2)
_RETRIES = 3

# Memory ranges with at most this gap in bytes are read with one READ_MEM
# command (the gap costs less than a READ_MEM command of 12 bytes)
_READ_GAP = 16


def merge_ranges(ranges: Iterable[tuple[int, int]], gap: int = 0) -> list[tuple[int, int]]:
    """Merges overlapping or close memory ranges (address, size)

    Returns:
        Sorted, disjoint ranges covering all given ranges
    """
    merged: list[tuple[int, int]] = []
    for addr, size in sorted(set(ranges)):
        if merged and addr <= merged[-1][0] + merged[-1][1] + gap:
            start, lengths = merged[-1]
            merged[-1] = (start, max(lengths, addr + size - start))
        else:
            merged.append((addr, size))
    return merged


class Connection(Protocol):
    """Byte stream to the runner, e.g. serial.Serial of pyserial"""
    def write(self, data: bytes, /) -> Any: ...
    def flush(self) -> None: ...
    def read(self, size: int, /) -> bytes: ...


def frame(data: bytes) -> bytes:
    """Stream frame with a part of a command stream"""
    return b'CPY1' + struct.pack('<I', len(data)) + data + struct.pack('<I', zlib.crc32(data))


def control_frame(code: int) -> bytes:
    """Control frame (CONTROL_ABORT, CONTROL_RESET, CONTROL_BOOTLOADER)"""
    return b'CPYC' + struct.pack('<I', code)


def message(msg_type: int, payload: bytes = b'') -> bytes:
    """Message of the runner to the host (encoder of the backchannel)"""
    assert len(payload) <= 255
    header = bytes((MSG_SYNC, msg_type, len(payload), msg_type ^ len(payload) ^ 0xFF))
    return header + payload + struct.pack('<H', binascii.crc_hqx(header[1:] + payload, 0))


class MessageReader():
    """Decodes the messages of the runner from a byte stream. Text output of
    the runner and bytes outside of messages (e.g. Zephyr console output) are
    collected as lines in output."""
    def __init__(self, con: Connection, output: 'deque[str] | list[str] | None' = None) -> None:
        self._con = con
        self._buffer = bytearray()  # Bytes received but not decoded
        self._line = bytearray()  # Incomplete line of text output
        self.output: deque[str] | list[str] = deque(maxlen=1000) if output is None else output

    def _read(self, size: int) -> bytes:
        while len(self._buffer) < size:
            part = self._con.read(size - len(self._buffer))
            if not part:
                raise TimeoutError(f"No answer from the runner, output: {list(self.output)[-10:]}")
            self._buffer += part
        data = bytes(self._buffer[:size])
        del self._buffer[:size]
        return data

    def _add_text(self, text: bytes) -> None:
        self._line += text
        *lines, rest = self._line.split(b'\n')
        for line in lines:
            self.output.append(line.decode('utf8', errors='replace').rstrip('\r'))
        self._line = bytearray(rest)

    def read(self) -> tuple[int, bytes]:
        """Reads the next message that is not text output

        Returns:
            Message type and payload
        """
        while True:
            sync = self._read(1)
            if sync[0] != MSG_SYNC:
                self._add_text(sync)
                continue
            header = self._read(3)
            if header[0] ^ header[1] ^ header[2] != 0xFF:
                # No message: search the next sync byte after this one
                self._buffer[:0] = header
                self._add_text(sync)
                continue
            rest = self._read(header[1] + 2)
            payload = rest[:-2]
            if binascii.crc_hqx(header + payload, 0) != struct.unpack('<H', rest[-2:])[0]:
                # Corrupted message: search the next sync byte after this one
                self._buffer[:0] = header + rest
                self._add_text(sync)
                continue
            if header[0] == MSG_TEXT:
                self._add_text(payload)
                continue
            return header[0], payload


class RunnerInfo(NamedTuple):
    """Description of a runner (MSG_INFO)

    Attributes:
        protocol: Protocol version (major, minor)
        board: Board name (CONFIG_BOARD of Zephyr)
        arch: Architecture of the stencils
        tick: Tick of the real-time execution in seconds
        frame_size: Maximum size of the command stream in a frame
        port: Serial port of the runner, None if unknown
        baudrate: Baud rate the serial port was opened with, None if unknown
    """
    protocol: tuple[int, int]
    board: str
    arch: str
    tick: float
    frame_size: int
    port: str | None = None
    baudrate: int | None = None

    def device(self) -> Device:
        """Device description of the runner"""
        baudrate = DEFAULT_BAUDRATE if self.baudrate is None else self.baudrate
        return Device(self.board, self.arch, self.tick, self.frame_size, baudrate)


def parse_info(payload: bytes, port: str | None = None) -> RunnerInfo:
    """Decodes the description of a runner (payload of MSG_INFO and MSG_READY)"""
    size = struct.calcsize(INFO_FORMAT)
    if len(payload) < size:
        raise RuntimeError(f"Invalid runner description of {len(payload)} bytes, expected at least {size}")
    major, minor, tick_us, frame_size, arch, board = struct.unpack_from(INFO_FORMAT, payload)
    return RunnerInfo((major, minor), board.rstrip(b'\0').decode('utf8', errors='replace'),
                      arch.rstrip(b'\0').decode('utf8', errors='replace'), tick_us / 1e6, frame_size, port)


def control(con: Connection, rx: MessageReader, code: int) -> None:
    """Sends a control frame and waits for its acknowledgement, other
    messages (e.g. of an aborted session) are skipped"""
    con.write(control_frame(code))
    con.flush()
    while True:
        msg_type, payload = rx.read()
        if msg_type == MSG_CONTROL and payload == bytes((code,)):
            return
        if msg_type == MSG_ERROR and payload == bytes((_ERR_CONTROL_CODE,)):
            raise RuntimeError(f"Control code {code} is not supported by the runner")


def request_info(con: Connection, rx: MessageReader, port: str | None = None) -> RunnerInfo:
    """Aborts a running command stream and requests the description of the
    runner. Raises RuntimeError for runners with an unsupported protocol."""
    from . import __version__

    control(con, rx, CONTROL_ABORT)
    con.write(control_frame(CONTROL_INFO))
    con.flush()
    where = f" on {port}" if port else ""
    update = f"update the firmware of the runner{where} (release v{__version__})"
    while True:
        msg_type, payload = rx.read()
        if msg_type == MSG_INFO:
            info = parse_info(payload, port)
            break
        if msg_type == MSG_ERROR and payload == bytes((_ERR_CONTROL_CODE,)):
            # Runners before protocol 2 have no CONTROL_INFO
            raise RuntimeError(f"Runner{where} uses protocol 1, copapy {__version__} requires "
                               f"protocol {PROTOCOL_MAJOR}: {update}")
    major, minor = info.protocol
    if major < PROTOCOL_MAJOR:
        raise RuntimeError(f"Runner{where} uses protocol {major}.{minor}, copapy {__version__} requires "
                           f"protocol {PROTOCOL_MAJOR}: {update}")
    if major > PROTOCOL_MAJOR:
        raise RuntimeError(f"Runner{where} uses protocol {major}.{minor}, copapy {__version__} supports "
                           f"protocol {PROTOCOL_MAJOR}: update copapy")
    return info


def open_serial_port(port: str, timeout: float, baudrate: int = DEFAULT_BAUDRATE) -> Any:
    """Opens the serial port of a runner

    RTS is not asserted: on boards with the auto-reset circuit (USB-UART
    bridge, RTS drives the reset pin) an asserted RTS resets the
    chip. Some drivers apply it only with the first write, which resets
    the runner in the middle of the first command.

    Arguments:
        port: Name of the serial port, e.g. 'COM16' or '/dev/ttyUSB0'
        timeout: Read timeout in seconds
        baudrate: Baud rate of the UART of the runner, USB serial ports
            (CDC ACM) ignore it

    Returns:
        Opened serial.Serial object
    """
    import serial  # pyserial

    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baudrate
    ser.timeout = timeout
    ser.rts = False
    ser.open()
    return ser


def runner_ports() -> list[str]:
    """Serial ports with the USB ids of the runners (devices.USB_IDS),
    requires pyserial"""
    from serial.tools import list_ports  # pyserial

    return sorted(p.device for p in list_ports.comports() if (p.vid, p.pid) in USB_IDS)


def probe_port(port: str, timeout: float,
               baudrate: int = DEFAULT_BAUDRATE) -> tuple[Any, MessageReader, RunnerInfo]:
    """Opens a serial port and requests the description of the runner

    Returns:
        Opened serial.Serial object, its message reader and the description
    """
    ser = open_serial_port(port, timeout, baudrate)
    try:
        rx = MessageReader(ser)
        return ser, rx, request_info(ser, rx, port)._replace(baudrate=baudrate)
    except TimeoutError as e:
        # A runner on a UART with another baud rate does not answer
        ser.close()
        raise TimeoutError(f"{e} (port opened with {baudrate} baud)") from None
    except BaseException:
        ser.close()
        raise


def scan_ports(timeout: float) -> list[tuple[RunnerInfo | None, str]]:
    """Requests the description of the runners on all ports with the USB ids
    of the runners (devices.USB_IDS), the ports are closed afterwards

    Returns:
        For each port the description or None and a message why the port
        is not usable
    """
    ret: list[tuple[RunnerInfo | None, str]] = []
    for port in runner_ports():
        try:
            ser, _, info = probe_port(port, timeout)
            ser.close()
            ret.append((info, f"{port}: {info.board} ({info.arch})"))
        except (OSError, RuntimeError) as e:  # TimeoutError is an OSError
            ret.append((None, f"{port}: {e}"))
    return ret


def check_device(info: RunnerInfo, device: Device | str | None) -> None:
    """Raises RuntimeError if the runner is not the requested device"""
    if device is None:
        return
    name, arch = (device, None) if isinstance(device, str) else (device.name, device.arch)
    if info.board != name or (arch is not None and info.arch != arch):
        where = f" on {info.port}" if info.port else ""
        expected = name if arch is None else f"{name} ({arch})"
        raise RuntimeError(f"Runner{where} is {info.board} ({info.arch}), expected {expected}")


class SerialTarget(_TaskTarget):
    """Target on a device running the Zephyr runner, connected over a serial
    port. The periodic tasks run in real time on the device after run()."""
    _batch_reads = True  # read_value reads all values with one command stream

    def __init__(self, port: str | None = None, device: Device | str | None = None, optimization: str = 'O3',
                 timeout: float = 10.0, connection: Connection | None = None, baudrate: int | None = None) -> None:
        """Connect to a device. The description of the device (board,
        architecture, tick, frame size) is requested from the runner.

        Arguments:
            port: Serial port (e.g. 'COM11' or '/dev/ttyACM0'), by default the
                runner is searched on the ports with the USB ids of the runners
                (devices.USB_IDS). Requires pyserial.
            device: Device description (e.g. copapy.devices.teensy41) or board
                name of the requested device: selects the runner if several are
                connected, a runner of another board or architecture is refused
            optimization: Optimization level of the stencils
            timeout: Timeout for answers of the runner in seconds
            connection: Already opened byte stream to the runner instead of a port
            baudrate: Baud rate of the serial port, by default the one of the
                device description (devices.DEFAULT_BAUDRATE for a board name).
                USB serial ports (CDC ACM) ignore it.
        """
        if baudrate is None:
            baudrate = device.baudrate if isinstance(device, Device) else DEFAULT_BAUDRATE
        self._owns_connection = connection is None
        if connection is not None:
            rx = MessageReader(connection)
            info = request_info(connection, rx)
        elif port is not None:
            connection, rx, info = probe_port(port, timeout, baudrate)
        else:
            connection, rx, info = self._find_runner(device, timeout, baudrate)
        self._con: Connection = connection
        self._rx = rx
        self.output = self._rx.output  # Last lines of output of the runner
        try:
            check_device(info, device)
        except RuntimeError:
            self.close()
            raise

        self.runner_info = info
        self.device = info.device()
        self.sdb = stencil_db_from_package(self.device.arch, optimization)
        self._values = {}
        self._init_tasks(self.device.tick)
        self.running = False
        self._data = bytearray()
        self._io_channels: list[IoChannel] = []

        self.io = self._list_io()

    @staticmethod
    def _find_runner(device: Device | str | None, timeout: float,
                     baudrate: int) -> tuple[Any, MessageReader, RunnerInfo]:
        """Opens the port of the requested device (or of the only runner)
        among the ports with the USB ids of the runners"""
        found: list[tuple[Any, MessageReader, RunnerInfo]] = []
        notes: list[str] = []
        for port in runner_ports():
            try:
                ser, rx, info = probe_port(port, timeout, baudrate)
            except (OSError, RuntimeError) as e:  # TimeoutError is an OSError
                notes.append(f"{port}: {e}")
                continue
            try:
                check_device(info, device)
                found.append((ser, rx, info))
            except RuntimeError:
                ser.close()
                notes.append(f"{port}: {info.board} ({info.arch})")

        wanted = '' if device is None else f" for {device if isinstance(device, str) else device.name}"
        ports = ''.join(f"\n  {n}" for n in notes)
        if not found:
            ids = ', '.join(f"{vid:04X}:{pid:04X}" for vid, pid in USB_IDS)
            raise RuntimeError(f"No runner{wanted} found on the serial ports with USB id {ids}{ports}")
        if len(found) > 1:
            for ser, _, _ in found:
                ser.close()
            runners = ', '.join(f"{info.port} ({info.board})" for _, _, info in found)
            raise RuntimeError(f"Several runners{wanted} found: {runners}, the port must be specified")
        return found[0]

    def _list_io(self) -> IoChannels:
        """I/O channels of the device, empty if not supported by the runner"""
        dw = binw.data_writer(self.sdb.byteorder)
        dw.write_com(binw.Command.LIST_IO)
        self._io_channels = []
        try:
            self._send(dw)
        except RuntimeError:
            return IoChannels([])  # Runner without LIST_IO
        return IoChannels(self._io_channels)

    def close(self) -> None:
        """Closes the serial port. The tasks keep running on the device."""
        if self._owns_connection:
            self._con.close()  # type: ignore[attr-defined]

    def __enter__(self) -> 'SerialTarget':
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _control(self, code: int) -> None:
        control(self._con, self._rx, code)

    def _receive(self) -> tuple[int, int]:
        """Reads the answer of the runner to a stream frame

        Returns:
            MSG_DONE and the state flag or MSG_ERROR and the error code
        """
        while True:
            msg_type, payload = self._rx.read()
            if msg_type == MSG_DONE:
                return msg_type, struct.unpack('<b', payload)[0]
            if msg_type == MSG_ERROR:
                return msg_type, payload[0]
            if msg_type == MSG_DATA:
                self._data += payload
            elif msg_type == MSG_IO:
                index, kind = struct.unpack_from('<HB', payload)
                name = payload[3:].decode('utf8', errors='replace')
                self._io_channels.append(IoChannel(index, IO_KINDS[kind] if kind < len(IO_KINDS) else f'kind{kind}', name))

    def _send(self, dw: binw.data_writer) -> None:
        dw.write_com(binw.Command.END_COM)
        data = dw.get_data()
        size = self.device.frame_size
        for i in range(0, len(data), size):
            last = i + size >= len(data)
            answer = (MSG_ERROR, 0)
            for _ in range(_RETRIES):
                self._con.write(frame(data[i:i + size]))
                self._con.flush()
                answer = self._receive()
                if answer[0] != MSG_ERROR or answer[1] not in _RETRY_ERRORS:
                    break
            if answer != (MSG_DONE, 1 if last else 0):
                msg_type, value = answer
                reason = f"state flag {value}" if msg_type == MSG_DONE else ERRORS.get(value, f"error {value}")
                raise RuntimeError(f"Runner error: {reason}, output: {list(self.output)[-10:]}")

    def _read_mem(self, addr: int, lengths: int) -> bytes:
        return self._read_mems([(addr, lengths)])[0]

    def _read_mems(self, ranges: list[tuple[int, int]]) -> list[bytes]:
        """Reads all ranges with one command stream, close ranges are
        merged into one READ_MEM command"""
        merged = merge_ranges(ranges, _READ_GAP)
        dw = binw.data_writer(self.sdb.byteorder)
        for addr, lengths in merged:
            dw.write_com(binw.Command.READ_MEM)
            dw.write_int(addr)
            dw.write_int(lengths)
        self._data = bytearray()
        self._send(dw)
        assert len(self._data) == sum(lengths for _, lengths in merged)

        starts = [addr for addr, _ in merged]
        offsets = list(itertools.accumulate((lengths for _, lengths in merged), initial=0))
        ret: list[bytes] = []
        for addr, lengths in ranges:
            i = bisect.bisect_right(starts, addr) - 1
            pos = offsets[i] + addr - starts[i]
            ret.append(bytes(self._data[pos:pos + lengths]))
        return ret

    def deploy(self, *tasks: Any) -> None:
        """Compiles the tasks for the device and loads them. Previously
        deployed tasks are removed, the device must be stopped.

        Arguments:
            tasks: Tasks or sequences of tasks. All other arguments (values,
                vectors, tensors, arrays and sequences of them) are the outputs
                of one additional task without period.
        """
        if self.running:
            raise RuntimeError("The tasks are running, stop() must be called before deploy")
        super().deploy(*tasks)

    def run(self) -> None:
        """Starts the real-time execution of the periodic tasks, all tasks are
        released at the start. Inputs can be written and outputs read
        while the tasks are running."""
        dw = binw.data_writer(self.sdb.byteorder)
        dw.write_com(binw.Command.START_TASKS)
        dw.write_int(round(self.tick * 1e6))
        self._send(dw)
        self.running = True

    def stop(self) -> None:
        """Stops the real-time execution after the running jobs"""
        dw = binw.data_writer(self.sdb.byteorder)
        dw.write_com(binw.Command.STOP_TASKS)
        self._send(dw)
        self.running = False

    def exec(self, task: Task | None = None) -> None:
        """Runs one job of a deployed task: reading inputs, computing and
        publishing the outputs. While the tasks are running, only tasks
        without period can be run.

        Arguments:
            task: Task to run, can be omitted if only one task is deployed
        """
        if self.running and self._tasks[self._task_index(task)].period is not None:
            raise RuntimeError("Periodic tasks can only be run by exec if the tasks are stopped")
        super().exec(task)

    def step(self, until: float) -> None:
        """Runs the periodic tasks in simulated time (not in real time) on the
        device, see LocalTarget.step. The tasks must be stopped."""
        if self.running:
            raise RuntimeError("Simulated time is not available while the tasks are running")
        super().step(until)

    def reset(self) -> None:
        """Resets the device, the connection must be opened again afterwards"""
        self._control(CONTROL_RESET)
        self.running = False
