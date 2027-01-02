#!/bin/sh
# Runs a copapy command file with the bare metal runner (src/coparun/coparun_baremetal.c,
# built by tools/xtensa/build.sh) in qemu-system-xtensa. The command file is loaded
# to the runner's command buffer, the runner writes its output and the patched
# code (DUMP_CODE) by semihosting.
#
# Usage: run_qemu.sh <runner.elf> <code_file> [memory_dump_file]
#        run_qemu.sh --version
#
# Prints the runner output and exits with the runner's return code.
# Requires qemu-system-xtensa (e.g. of the Zephyr SDK) in PATH or in
# ~/zephyr-sdk-1.0.1/hosttools.

set -eu

PATH="$PATH:$HOME/zephyr-sdk-1.0.1/hosttools/sysroots/x86_64-pokysdk-linux/usr/bin"
QEMU=qemu-system-xtensa
COMMAND_BUFFER_ADDR=0x04000000  # must match coparun_baremetal.c
TIMEOUT=${COPARUN_TIMEOUT:-60}

if [ "${1:-}" = "--version" ]; then
    exec $QEMU --version
fi

if [ $# -lt 2 ]; then
    echo "Usage: $0 <runner.elf> <code_file> [memory_dump_file]" >&2
    exit 1
fi

RUNNER=$(realpath "$1")
CODE_FILE=$(realpath "$2")
DUMP_FILE=${3:-}

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

# Entry point of the runner: the sim machine starts at the reset vector of
# the core instead of the entry point of the ELF file
ENTRY=$(od -A n -t x4 -j 24 -N 4 "$RUNNER" | tr -d ' ')

# qemu runs in TMP_DIR: the runner writes the dump file there by semihosting
RET=0
(cd "$TMP_DIR" && timeout "$TIMEOUT" $QEMU -M sim -cpu de233_fpu -semihosting -nographic -monitor none \
    -kernel "$RUNNER" -device loader,addr=0x$ENTRY,cpu-num=0 \
    -device loader,file="$CODE_FILE",addr=$COMMAND_BUFFER_ADDR) || RET=$?

if [ $RET -eq 124 ]; then
    echo "Running $RUNNER in $QEMU timed out ($TIMEOUT s)" >&2
    exit 124
fi

if [ -n "$DUMP_FILE" ] && [ -f "$TMP_DIR/coparun_dump.bin" ]; then
    mv "$TMP_DIR/coparun_dump.bin" "$DUMP_FILE"
fi
exit "$RET"
