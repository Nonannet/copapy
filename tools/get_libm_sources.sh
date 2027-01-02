#!/bin/bash
# Fetches the sources of the math functions linked into the stencils, if not
# already present (sourced by tools/build_stencils.sh and tools/test_stencil_aux.sh):
#
#   picolibc   libm (accurate math functions)          -> $PICOLIBC  (default build/src/picolibc)
#   CMSIS-DSP  fast math functions of the MCU targets  -> $CMSIS_DSP (default build/src/CMSIS-DSP)
#   GCC        libgcc of the Xtensa targets (on demand by get_libgcc_xtensa_sources)
#                                                      -> $GCC_SRC   (default build/src/gcc)
#
# The license files of both are copied to build/licenses.

PICOLIBC_VERSION=1.8.12
CMSIS_DSP_VERSION=v1.18.0

PICOLIBC=${PICOLIBC:-build/src/picolibc}
CMSIS_DSP=${CMSIS_DSP:-build/src/CMSIS-DSP}

if [[ ! -d $PICOLIBC/libm ]]; then
    git -c advice.detachedHead=false clone --quiet --depth 1 --branch $PICOLIBC_VERSION \
        --filter=blob:none --sparse https://github.com/picolibc/picolibc.git $PICOLIBC
    git -C $PICOLIBC sparse-checkout set libm libc/include
fi

if [[ ! -d $CMSIS_DSP/Source ]]; then
    git -c advice.detachedHead=false clone --quiet --depth 1 --branch $CMSIS_DSP_VERSION \
        --filter=blob:none --sparse https://github.com/ARM-software/CMSIS-DSP.git $CMSIS_DSP
    git -C $CMSIS_DSP sparse-checkout set Include PrivateInclude Source/FastMathFunctions \
        Source/CommonTables ComputeLibrary
fi

# Fetches the libgcc sources of the Xtensa targets if not already present:
# the libgcc of the toolchain uses the windowed ABI, the stencils the call0
# ABI (libgcc functions are covered by the GCC Runtime Library Exception and
# require no license file). The version must match the toolchain.
GCC_VERSION=14.3.0
GCC_SRC=${GCC_SRC:-build/src/gcc}

get_libgcc_xtensa_sources() {
    if [[ ! -f $GCC_SRC/libgcc/config/xtensa/lib1funcs.S ]]; then
        git -c advice.detachedHead=false clone --quiet --depth 1 --branch releases/gcc-$GCC_VERSION \
            --filter=blob:none --sparse https://github.com/gcc-mirror/gcc.git $GCC_SRC
        git -C $GCC_SRC sparse-checkout set libgcc/config/xtensa
    fi
}

mkdir -p build/licenses
cp $PICOLIBC/COPYING.picolibc build/licenses/LICENSE-PICOLIBC.txt
cp $CMSIS_DSP/LICENSE build/licenses/LICENSE-CMSIS-DSP.txt
cp $CMSIS_DSP/ComputeLibrary/LICENSE.txt build/licenses/LICENSE-CMSIS-DSP-ComputeLibrary.txt
