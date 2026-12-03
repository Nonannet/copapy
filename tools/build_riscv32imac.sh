#!/bin/bash
# Builds the stencil object file for RV32IMAC without FPU (soft float, ilp32
# ABI), e.g. ESP32-C6. Math functions and the soft float routines are linked
# from picolibc and libgcc of the RISC-V toolchain of the Zephyr SDK.
#
# Usage: tools/build_riscv32imac.sh
#
# The stencils are compiled from build/stencils/stencils.c
# (python stencils/generate_stencils.py build/stencils/stencils.c).
#
# Toolchain: riscv64-zephyr-elf of the Zephyr SDK in PATH, in
# $ZEPHYR_SDK_INSTALL_DIR/gnu or in ~/zephyr-sdk-*/gnu

set -eu

for dir in ${ZEPHYR_SDK_INSTALL_DIR:+"$ZEPHYR_SDK_INSTALL_DIR"/gnu/riscv64-zephyr-elf/bin} \
           ~/zephyr-sdk-*/gnu/riscv64-zephyr-elf/bin /opt/zephyr-sdk*/gnu/riscv64-zephyr-elf/bin; do
    if [[ -x "$dir/riscv64-zephyr-elf-gcc" ]]; then
        PATH="$PATH:$dir"
        break
    fi
done

CROSS=riscv64-zephyr-elf
CPU_FLAGS="-march=rv32imac_zicsr_zifencei -mabi=ilp32"
# -mcmodel=medany for PC relative addressing, -mno-relax to avoid linker
# relaxation relocations (see crosscompile.sh)
FLAGS="-fno-pic -ffunction-sections -mcmodel=medany -mno-relax"
DEST=src/copapy/obj/stencils_riscv32imac_O3.o

mkdir -p build/stencils src/copapy/obj

$CROSS-gcc $CPU_FLAGS $FLAGS -O3 -c build/stencils/stencils.c -o build/stencils/stencils_riscv32imac.o

# Math functions of picolibc are in libc.a (they do not use errno)
$CROSS-ld -m elf32lriscv -r \
    build/stencils/stencils_riscv32imac.o \
    $($CROSS-gcc $CPU_FLAGS -print-file-name=libm.a) \
    $($CROSS-gcc $CPU_FLAGS -print-file-name=libc.a) \
    $($CROSS-gcc $CPU_FLAGS -print-libgcc-file-name) \
    -o $DEST

$CROSS-objdump -d -x $DEST > build/stencils/stencils_riscv32imac_O3.asm
