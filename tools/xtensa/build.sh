#!/bin/bash
# Builds the bare metal runner for running tests of the xtensa_esp32s3 stencils
# in qemu-system-xtensa (tools/xtensa/run_qemu.sh). The stencils are built by
# tools/build_stencils.sh.
#
# Usage: tools/xtensa/build.sh
#
# Toolchain: xtensa-espressif_esp32s3_zephyr-elf of the Zephyr SDK (in PATH or
# in ~/zephyr-sdk-1.0.1) with picolibc. The runner uses the windowed ABI and
# calls the program code (call0 ABI) by src/coparun/xtensa_call0_shim.S.
#
# qemu has no ESP32-S3 core: the runner runs on the core de233_fpu of the sim
# machine, which has the instructions of the ESP32-S3 used by the stencils
# (e.g. the single precision FPU with division and square root instructions).
# Memory: system RAM at 0 to 128 MiB; runner code at 1 MiB, data, heap and
# stack at 2 to 34 MiB, command stream at 64 MiB (COMMAND_BUFFER_ADDR of
# src/coparun/coparun_baremetal.c).

set -eu

PATH="$PATH:$HOME/zephyr-sdk-1.0.1/gnu/xtensa-espressif_esp32s3_zephyr-elf/bin"
CC=xtensa-espressif_esp32s3_zephyr-elf-gcc

echo "--------------xtensa runner----------------"
mkdir -p build/runner

# --oslib=semihost: stdio and file access of picolibc by semihosting
$CC -O2 -g --oslib=semihost \
    -Wall -Wextra -Wshadow \
    -DCOPARUN_BARE_METAL -DENABLE_BASIC_LOGGING \
    -Wl,--defsym=__flash=0x00100000 -Wl,--defsym=__flash_size=0x00100000 \
    -Wl,--defsym=__ram=0x00200000 -Wl,--defsym=__ram_size=0x02000000 \
    src/coparun/runmem.c src/coparun/tasks.c \
    src/coparun/coparun_baremetal.c \
    src/coparun/mem_man.c \
    src/coparun/xtensa_call0_shim.S \
    -o build/runner/coparun-xtensa.elf
