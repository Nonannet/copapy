"""Stencils for RV32IMAC without FPU (soft float, e.g. ESP32-C6) with the
RISC-V 32 runner (rv32gc, Linux) in qemu-user: the stencil code does not
use the floating point registers, the entry point has no arguments."""
import pytest

from runner_helpers import qemu_command, run_runner_test

ARCH = 'riscv32imac'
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
