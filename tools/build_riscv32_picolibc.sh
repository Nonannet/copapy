#!/bin/bash
# Builds the stencil object file for 32 bit RISC-V microcontrollers. The math
# functions are linked from picolibc and libgcc of the RISC-V toolchain of the
# Zephyr SDK.
#
# Usage: tools/build_riscv32_picolibc.sh <arch>
#
#   riscv32imafc  RV32IMAFC with single precision FPU (ilp32f ABI), e.g. the
#                 HP cores of the ESP32-P4. picolibc uses single precision
#                 implementations of the float math functions for this target
#                 (MUSL uses double arithmetic in expf, logf, powf, sinf, ...,
#                 which is emulated in software without double precision FPU)
#
# The stencils are compiled from build/stencils/stencils.c
# (python stencils/generate_stencils.py build/stencils/stencils.c).
#
# Toolchain: riscv64-zephyr-elf of the Zephyr SDK in PATH, in
# $ZEPHYR_SDK_INSTALL_DIR/gnu or in ~/zephyr-sdk-*/gnu or /opt/zephyr-sdk*/gnu

set -eu

ARCH=${1:?"Usage: $0 riscv32imafc"}

case $ARCH in
    riscv32imafc) CPU_FLAGS="-march=rv32imafc_zicsr_zifencei -mabi=ilp32f" ;;
    *) echo "Unknown architecture: $ARCH" >&2; exit 1 ;;
esac

for dir in ${ZEPHYR_SDK_INSTALL_DIR:+"$ZEPHYR_SDK_INSTALL_DIR"/gnu/riscv64-zephyr-elf/bin} \
           ~/zephyr-sdk-*/gnu/riscv64-zephyr-elf/bin /opt/zephyr-sdk*/gnu/riscv64-zephyr-elf/bin; do
    if [[ -x "$dir/riscv64-zephyr-elf-gcc" ]]; then
        PATH="$PATH:$dir"
        break
    fi
done

CROSS=riscv64-zephyr-elf
# -mcmodel=medany for PC relative addressing, -mno-relax to avoid linker
# relaxation relocations (see crosscompile.sh)
FLAGS="-fno-pic -ffunction-sections -mcmodel=medany -mno-relax"
DEST=src/copapy/obj/stencils_${ARCH}_O3.o

mkdir -p build/stencils src/copapy/obj

$CROSS-gcc $CPU_FLAGS $FLAGS -O3 -c build/stencils/stencils.c -o build/stencils/stencils_$ARCH.o

# The math functions of picolibc are in libc.a (they do not use errno)
$CROSS-ld -m elf32lriscv -r \
    build/stencils/stencils_$ARCH.o \
    $($CROSS-gcc $CPU_FLAGS -print-file-name=libc.a) \
    $($CROSS-gcc $CPU_FLAGS -print-libgcc-file-name) \
    -o $DEST

# Absolute addresses in data sections (e.g. switch jump tables) can not be
# patched by the runner
if $CROSS-readelf -r $DEST | grep -E "^Relocation section '\.rela\.(s?rodata|s?data)" >&2; then
    echo "Error: relocations in data sections in $DEST" >&2
    exit 1
fi

$CROSS-objdump -d -x $DEST > build/stencils/stencils_${ARCH}_O3.asm
