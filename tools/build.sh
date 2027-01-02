#!/bin/bash
# Builds the stencil object files (tools/build_stencils.sh) and the runners
# for testing them (build/runner/coparun*)
#
# Usage: tools/build.sh [target ...]   (default: x86_64, all: all targets)
#
# Targets: see tools/build_stencils.sh, e.g. tools/build.sh armv7 armv7mthumb

set -eu

TARGETS=${*:-x86_64}
if [[ $TARGETS == all ]]; then
    TARGETS="x86_64 x86 arm64 armv6 armv7 riscv32 riscv64 tricore"
    bash tools/build_stencils.sh
else
    bash tools/build_stencils.sh $TARGETS
fi

PATH="$PATH:$PWD/build/riscv_gcc/riscv/bin"
mkdir -p build/runner

# Builds a Linux runner: build_runner <output name> <compiler> [flags]
build_runner() {
    local out=$1 cc=$2
    shift 2
    for c in $cc $cc-13 $cc-12 $cc-14; do
        if command -v $c > /dev/null; then cc=$c; break; fi
    done
    echo "-------------- runner $out --------------"
    $cc "$@" -static -O3 -DENABLE_LOGGING \
        -Wall -Wextra -Wconversion -Wsign-conversion -Wshadow -Wstrict-overflow \
        src/coparun/runmem.c src/coparun/tasks.c src/coparun/coparun.c src/coparun/mem_man.c \
        -o build/runner/$out
}

for target in $TARGETS; do
    case $target in
        x86_64)
            build_runner coparun gcc ;;
        x86)
            build_runner coparun-x86 i686-linux-gnu-gcc ;;
        arm64)
            build_runner coparun-aarch64 aarch64-linux-gnu-gcc ;;
        armv6)
            build_runner coparun-armv6 arm-linux-gnueabihf-gcc -march=armv6 -mfpu=vfp -mfloat-abi=hard -marm ;;
        armv7*|armv8*)
            # One runner for ARMv7 and the Thumb code of Cortex-A and Cortex-M
            build_runner coparun-armv7 arm-linux-gnueabihf-gcc -march=armv7-a -mfpu=neon-vfpv3 -mfloat-abi=hard ;;
        riscv32)
            build_runner coparun-riscv32 riscv32-unknown-linux-musl-gcc ;;
        riscv64)
            build_runner coparun-riscv64 riscv64-linux-gnu-gcc ;;
        tricore)
            # Bare metal runner for qemu-system-tricore
            bash tools/tricore/build.sh ;;
        xtensa_esp32s3)
            # Bare metal runner for qemu-system-xtensa
            bash tools/xtensa/build.sh ;;
    esac
done
