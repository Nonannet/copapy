"""Stencils for Xtensa LX7 with single precision FPU (call0 ABI, ESP32-S3) with
the bare metal runner (windowed ABI) in qemu-system-xtensa. qemu has no ESP32-S3
core, the runner runs on the core de233_fpu of the sim machine (tools/xtensa/build.sh)."""
import os

import pytest

from runner_helpers import run_runner_test

ARCH = 'xtensa_esp32s3'
RUNNER = 'build/runner/coparun-xtensa.elf'
# No qemu-user exists for Xtensa: The bare metal runner is run in
# qemu-system-xtensa by this script (on Windows in WSL)
QEMU = (['wsl'] if os.name == 'nt' else []) + ['sh', 'tools/xtensa/run_qemu.sh']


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
