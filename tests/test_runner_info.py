"""Tests for the description of the runner (CONTROL_INFO, MSG_INFO) and the
selection of the device by SerialTarget, with a simulated runner"""
import struct

import pytest

import copapy as cp
from copapy import _serial
from copapy.devices import DEFAULT_BAUDRATE
from copapy._serial import (CONTROL_ABORT, CONTROL_INFO, INFO_FORMAT, MSG_CONTROL, MSG_DONE, MSG_ERROR, MSG_INFO,
                            PROTOCOL_MAJOR, PROTOCOL_MINOR, MessageReader, RunnerInfo, check_device, message,
                            parse_info, request_info)


def info_payload(board: str = 'teensy41', arch: str = 'armv7mthumb_fpv5', tick_us: int = 100,
                 frame_size: int = 4096, major: int = PROTOCOL_MAJOR, minor: int = PROTOCOL_MINOR) -> bytes:
    return struct.pack(INFO_FORMAT, major, minor, tick_us, frame_size, arch.encode(), board.encode())


class FakeRunner():
    """Connection to a simulated runner: control frames are answered as by
    the Zephyr runner, each stream frame by MSG_DONE with the state flag 1"""
    def __init__(self, info: bytes | None = None) -> None:
        self.info = info  # None: runner without CONTROL_INFO (protocol 1)
        self.rx = b''
        self.tx = b''

    def write(self, data: bytes) -> None:
        self.rx += data
        while len(self.rx) >= 8:
            magic, value = self.rx[:4], struct.unpack_from('<I', self.rx, 4)[0]
            if magic == b'CPYC':
                self.rx = self.rx[8:]
                if value == CONTROL_ABORT:
                    self.tx += message(MSG_CONTROL, bytes((value,)))
                elif value == CONTROL_INFO and self.info is not None:
                    self.tx += message(MSG_INFO, self.info)
                else:
                    self.tx += message(MSG_ERROR, b'\x04')
            elif magic == b'CPY1' and len(self.rx) >= 12 + value:
                self.rx = self.rx[12 + value:]
                self.tx += message(MSG_DONE, b'\x01')
            else:
                break

    def flush(self) -> None:
        pass

    def read(self, size: int) -> bytes:
        part, self.tx = self.tx[:size], self.tx[size:]
        return part


def test_parse_info() -> None:
    assert struct.calcsize(INFO_FORMAT) == 68
    info = parse_info(info_payload(tick_us=250, frame_size=1024), 'COM3')
    assert info == RunnerInfo((PROTOCOL_MAJOR, PROTOCOL_MINOR), 'teensy41', 'armv7mthumb_fpv5', 250e-6, 1024, 'COM3')

    # Strings of the full length have no terminating zero
    info = parse_info(info_payload(board='b' * 32, arch='a' * 24))
    assert (info.board, info.arch) == ('b' * 32, 'a' * 24)

    # Fields appended by a later minor version are ignored
    assert parse_info(info_payload() + b'\x01\x02\x03\x04').board == 'teensy41'
    with pytest.raises(RuntimeError):
        parse_info(info_payload()[:-1])


def test_request_info() -> None:
    con = FakeRunner(info_payload())
    info = request_info(con, MessageReader(con))
    assert info.device().arch == 'armv7mthumb_fpv5'
    assert info.device().tick == 1e-4


@pytest.mark.parametrize('info, match', [
    (None, 'protocol 1,.*update the firmware'),
    (info_payload(major=PROTOCOL_MAJOR - 1), 'update the firmware'),
    (info_payload(major=PROTOCOL_MAJOR + 1), 'update copapy'),
])
def test_unsupported_protocol(info: bytes | None, match: str) -> None:
    con = FakeRunner(info)
    with pytest.raises(RuntimeError, match=match):
        request_info(con, MessageReader(con))


def test_check_device() -> None:
    info = parse_info(info_payload(), 'COM3')
    check_device(info, None)
    check_device(info, 'teensy41')
    check_device(info, cp.devices.teensy41)
    with pytest.raises(RuntimeError, match='COM3 is teensy41'):
        check_device(info, 'rpi_pico2')
    with pytest.raises(RuntimeError):
        check_device(info, cp.devices.Device('teensy41', 'armv8mthumb'))


def test_serial_target_device_from_runner() -> None:
    tg = cp.SerialTarget(connection=FakeRunner(info_payload(tick_us=1000, frame_size=2048)))
    assert (tg.device.name, tg.device.arch, tg.device.frame_size) == ('teensy41', 'armv7mthumb_fpv5', 2048)
    assert tg.tick == 1e-3
    assert tg.runner_info.protocol == (PROTOCOL_MAJOR, PROTOCOL_MINOR)
    assert tg.sdb.byteorder == 'little'
    assert tg.runner_info.baudrate is None and tg.device.baudrate == DEFAULT_BAUDRATE

    with pytest.raises(RuntimeError, match='expected mps2'):
        cp.SerialTarget(device=cp.devices.mps2_an500, connection=FakeRunner(info_payload()))


def test_find_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    runners = {'COM3': FakeRunner(info_payload()),
               'COM4': FakeRunner(info_payload('mps2')),
               'COM5': FakeRunner(None)}  # old firmware
    closed: list[str] = []

    class FakeSerial(FakeRunner):
        def __init__(self, port: str) -> None:
            self.__dict__ = runners[port].__dict__
            self.port = port

        def close(self) -> None:
            closed.append(self.port)

    monkeypatch.setattr(_serial, 'runner_ports', lambda: sorted(runners))
    monkeypatch.setattr(_serial, 'open_serial_port', lambda port, timeout, baudrate: FakeSerial(port))

    tg = cp.SerialTarget(device='mps2')
    assert tg.device.name == 'mps2' and tg.runner_info.port == 'COM4'
    assert sorted(closed) == ['COM3', 'COM5']

    with pytest.raises(RuntimeError, match='Several runners'):
        cp.SerialTarget()
    with pytest.raises(RuntimeError, match='No runner for esp32p4x_function_ev_board found(.|\n)*COM5: .*protocol 1'):
        cp.SerialTarget(device=cp.devices.esp32p4)

    assert [info.board for info in cp.devices.scan()] == ['teensy41', 'mps2']


def test_baudrate(monkeypatch: pytest.MonkeyPatch) -> None:
    # The port is opened with the baud rate of the device description
    opened: list[int] = []

    def open_serial_port(port: str, timeout: float, baudrate: int) -> FakeRunner:
        opened.append(baudrate)
        return FakeRunner(info_payload('esp32p4x_function_ev_board', 'riscv32imafc'))

    monkeypatch.setattr(_serial, 'open_serial_port', open_serial_port)

    tg = cp.SerialTarget('COM16', cp.devices.esp32p4)
    assert tg.runner_info.baudrate == tg.device.baudrate == cp.devices.esp32p4.baudrate == 2000000
    cp.SerialTarget('COM16', cp.devices.esp32p4, baudrate=921600)
    cp.SerialTarget('COM16', 'esp32p4x_function_ev_board')
    assert opened == [2000000, 921600, DEFAULT_BAUDRATE]


def test_baudrate_in_timeout_message(monkeypatch: pytest.MonkeyPatch) -> None:
    # A runner on a UART with another baud rate does not answer
    class Silent(FakeRunner):
        def write(self, data: bytes) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(_serial, 'open_serial_port', lambda port, timeout, baudrate: Silent())
    with pytest.raises(TimeoutError, match='port opened with 115200 baud'):
        cp.SerialTarget('COM16')
