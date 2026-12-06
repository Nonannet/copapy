#!/bin/bash
# Builds the bare metal runner for running tests in qemu-system-tricore
# (tools/tricore/run_qemu.sh). The stencils are built by tools/build_stencils.sh.
#
# Usage: tools/tricore/build.sh
#
# Toolchain: https://github.com/NoMore201/tricore-gcc-toolchain/releases/download/11.3.1-20250101/tricore-gcc-11.3.1-20250101-linux.zip
# in PATH or in /opt/tricore

set -eu

PATH="$PATH:/opt/tricore/bin"

echo "--------------tricore runner----------------"
mkdir -p build/runner

# AURIX TC2xx (TriCore 1.6.1), matches the qemu cpu tc27x
tricore-elf-gcc -mcpu=tc27xx -O2 -g \
    -Wall -Wextra -Wshadow \
    -DCOPARUN_BARE_METAL -DENABLE_BASIC_LOGGING \
    -T tools/tricore/memory-qemu.x \
    src/coparun/runmem.c src/coparun/tasks.c \
    src/coparun/coparun_baremetal.c \
    src/coparun/mem_man.c \
    -o build/runner/coparun-tricore.elf
