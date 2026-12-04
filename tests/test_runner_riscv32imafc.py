"""Stencils for RV32IMAFC with single precision FPU (ilp32f ABI, e.g. ESP32-P4)
with the RISC-V 32 runner (rv32gc, ilp32d, Linux) in qemu-user: the entry point
has no arguments, float values are passed in the same registers with both ABIs."""
import pytest

from runner_helpers import qemu_command, run_runner_test

ARCH = 'riscv32imafc'
RUNNER = 'build/runner/coparun-riscv32'
QEMU = qemu_command('qemu-riscv32', guest_base=True)


@pytest.mark.runner
def test_ops() -> None:
    run_runner_test('ops', ARCH, RUNNER, QEMU)


@pytest.mark.runner
def test_math() -> None:
    run_runner_test('math', ARCH, RUNNER, QEMU)


@pytest.mark.runner
def test_vector() -> None:
    run_runner_test('vector', ARCH, RUNNER, QEMU)


@pytest.mark.runner
def test_array() -> None:
    run_runner_test('array', ARCH, RUNNER, QEMU)


if __name__ == "__main__":
    test_ops()
    test_math()
    test_vector()
    test_array()
