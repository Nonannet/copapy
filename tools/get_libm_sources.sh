#!/bin/bash
# Fetches the sources of the math functions linked into the stencils, if not
# already present (sourced by tools/build_stencils.sh and tools/test_stencil_aux.sh):
#
#   picolibc   libm (accurate math functions)          -> $PICOLIBC  (default build/src/picolibc)
#   CMSIS-DSP  fast math functions of the MCU targets  -> $CMSIS_DSP (default build/src/CMSIS-DSP)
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

mkdir -p build/licenses
cp $PICOLIBC/COPYING.picolibc build/licenses/LICENSE-PICOLIBC.txt
cp $CMSIS_DSP/LICENSE build/licenses/LICENSE-CMSIS-DSP.txt
cp $CMSIS_DSP/ComputeLibrary/LICENSE.txt build/licenses/LICENSE-CMSIS-DSP-ComputeLibrary.txt
