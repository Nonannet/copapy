import pytest

from runner_helpers import qemu_command, run_runner_test

ARCH = 'armv81mthumb'
RUNNER = 'build/runner/coparun-armv7'  # Cortex-M Thumb code runs on the ARMv7 runner
QEMU = qemu_command('qemu-arm', guest_base=True) + ['-cpu', 'max']  # FPv5 instructions (e.g. vrintm)


@pytest.mark.runner
def test_ops() -> None:
    run_runner_test('ops', ARCH, RUNNER, QEMU)


@pytest.mark.runner
@pytest.mark.skip(reason="The math functions use Armv8.1-M instructions (e.g. lsll in __rem_pio2f), which the Cortex-A CPU "
                         "of the ARMv7 runner executes as different instructions")
def test_math() -> None:
    run_runner_test('math', ARCH, RUNNER, QEMU)


@pytest.mark.runner
def test_vector() -> None:
    run_runner_test('vector', ARCH, RUNNER, QEMU)


@pytest.mark.runner
@pytest.mark.skip(reason="The array kernels use Helium (MVE) instructions, which do not exist on the Cortex-A CPU of the ARMv7 runner")
def test_array() -> None:
    run_runner_test('array', ARCH, RUNNER, QEMU)


if __name__ == "__main__":
    test_ops()
    test_math()
    test_vector()
