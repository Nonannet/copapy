"""Runs the test programs on the Zephyr runner (targets/zephyr). The
command stream is sent split into frames over the console UART, the runner
answers with binary messages (see docs/source/runner_transfer.md).

By default the runners for the boards mps2/an500 (Cortex-M7) and
mps2/an521/cpu0 (Cortex-M33 as on the RP2350) are run in qemu-system-arm,
build them with:
    tools/build_zephyr.sh mps2/an500
    tools/build_zephyr.sh mps2/an521/cpu0

To run the tests on a board (e.g. Teensy 4.1 or Pico 2) set the environment
variable COPARUN_SERIAL_PORT to the serial port of its console (requires
pyserial).
"""
import os
import subprocess
import threading
import warnings
from typing import Sequence

import pytest

from copapy._serial import (CONTROL_ABORT, CONTROL_RESET, MSG_CONTROL, MSG_DONE, MSG_READY, Connection,
                            MessageReader, control_frame, frame)
from runner_helpers import check_for_qemu, qemu_command, run_runner_test

ARCH = 'armv7mthumb_fpv5'
SERIAL_PORT = os.environ.get('COPARUN_SERIAL_PORT', '')
# Zephyr board names (file name of the runner) and qemu machines, the Cortex-M7
# stencils run on both. The mps2/an521/cpu0 image runs on the single core
# mps2-an505 (same memory map), only there the Cortex-M33 of qemu has an FPU.
# On a real board (COPARUN_SERIAL_PORT) the tests run once.
BOARDS = {'mps2_an500': 'mps2-an500', 'mps2_an521_cpu0': 'mps2-an505'}
if SERIAL_PORT:
    BOARDS = dict(list(BOARDS.items())[:1])
TOL = 5e-5  # sin and cos of CMSIS-DSP are based on a table with linear interpolation
TIMEOUT = 120  # s
FRAME_SIZE = 4096  # CONFIG_COPARUN_MAX_FRAME_SIZE


class PipeConnection():
    """Connection to the runner in qemu over stdin and stdout"""
    def __init__(self, proc: 'subprocess.Popen[bytes]') -> None:
        assert proc.stdin and proc.stdout
        self.stdin = proc.stdin
        self.stdout = proc.stdout

    def write(self, data: bytes) -> None:
        self.stdin.write(data)

    def flush(self) -> None:
        self.stdin.flush()

    def read(self, size: int) -> bytes:
        return self.stdout.read(size)


def read_until(rx: MessageReader, msg_type: int) -> bytes:
    """Reads the messages of the runner up to one of msg_type and returns its payload"""
    while True:
        received, payload = rx.read()
        if received == msg_type:
            return payload


def send_stream(con: Connection, rx: MessageReader, data: bytes) -> int:
    """Sends a command stream in frames, each frame is answered by the runner

    Returns:
        State flag of the parser after the last frame (1: END_COM reached)
    """
    ret = 0
    for i in range(0, len(data), FRAME_SIZE):
        con.write(frame(data[i:i + FRAME_SIZE]))
        con.flush()
        msg_type, payload = rx.read()
        assert msg_type == MSG_DONE, f"Runner error {payload!r}\n -Output: {rx.output}"
        ret = int.from_bytes(payload, 'little', signed=True)
        if ret != 0:
            break
    return ret


def run_zephyr_program(runner: str, path: str, qemu: Sequence[str] = ()) -> str | None:
    """Run a command file on the Zephyr runner in qemu or on a board

    Returns:
        Runner output or None if runner or qemu are not available (test skipped with a warning)
    """
    with open(path, 'rb') as f:
        data = f.read()

    lines: list[str] = []
    error = ''
    ret = 0

    if SERIAL_PORT:
        import serial  # pyserial

        with serial.Serial(SERIAL_PORT, 115200, timeout=10) as ser:
            # The board may be in the middle of a command stream of an aborted run
            ser.write(control_frame(CONTROL_ABORT))
            rx = MessageReader(ser, [])
            while read_until(rx, MSG_CONTROL) != bytes((CONTROL_ABORT,)):
                pass
            rx.output = lines
            ret = send_stream(ser, rx, data)
    else:
        if not check_for_qemu(qemu):
            warnings.warn(f"{qemu[1] if qemu[0] == 'wsl' else qemu[0]} not found, test with {runner} skipped!", UserWarning)
            return None
        if not os.path.isfile(runner):
            warnings.warn(f"{runner} not found, test skipped!", UserWarning)
            return None

        proc = subprocess.Popen(list(qemu) + ['-kernel', runner], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin and proc.stdout and proc.stderr
        watchdog = threading.Timer(TIMEOUT, proc.kill)
        watchdog.start()

        try:
            con = PipeConnection(proc)
            rx = MessageReader(con, lines)
            read_until(rx, MSG_READY)
            ret = send_stream(con, rx, data)
            proc.stdin.write(control_frame(CONTROL_RESET))  # terminates qemu (-no-reboot)
            proc.stdin.flush()
            proc.wait()
        finally:
            watchdog.cancel()
            proc.kill()
        error = proc.stderr.read().decode('utf8', errors='replace')

    result = '\n'.join(lines)
    print('* Output from runner:\n--')
    print(result)
    print('--')

    assert ret == 1, f"\n -State flag: {ret}\n -Error occurred: {error}\n -Output: {result}"
    assert 'Return value: 1' in result
    return result


def runner_and_qemu(board: str) -> tuple[str, list[str]]:
    """Path of the runner and qemu command for a board"""
    # Path of qemu-system-arm, e.g. from the host tools of the Zephyr SDK
    qemu = qemu_command(os.environ.get('QEMU_SYSTEM_ARM', 'qemu-system-arm')) + [
        '-M', BOARDS[board], '-display', 'none', '-monitor', 'none', '-serial', 'stdio', '-no-reboot']
    return f'build/runner/coparun-zephyr-{board}.elf', qemu


@pytest.mark.runner
@pytest.mark.parametrize('board', BOARDS)
def test_ops(board: str) -> None:
    run_runner_test('ops', ARCH, *runner_and_qemu(board), run=run_zephyr_program)


@pytest.mark.runner
@pytest.mark.parametrize('board', BOARDS)
def test_math(board: str) -> None:
    run_runner_test('math', ARCH, *runner_and_qemu(board), TOL, run=run_zephyr_program)


@pytest.mark.runner
@pytest.mark.parametrize('board', BOARDS)
def test_vector(board: str) -> None:
    run_runner_test('vector', ARCH, *runner_and_qemu(board), TOL, run=run_zephyr_program)


@pytest.mark.runner
@pytest.mark.parametrize('board', BOARDS)
def test_array(board: str) -> None:
    run_runner_test('array', ARCH, *runner_and_qemu(board), TOL, run=run_zephyr_program)


if __name__ == "__main__":
    for b in BOARDS:
        test_ops(b)
        test_math(b)
        test_vector(b)
        test_array(b)
