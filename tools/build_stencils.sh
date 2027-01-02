#!/bin/bash
# Builds the stencil object files src/copapy/obj/stencils_<target>_O3.o and
# their assembly listings build/stencils/stencils_<target>_O3.asm
#
# Usage: tools/build_stencils.sh [target ...]   (default: all targets)
#
# A stencil object file contains the stencils (stencils/generate_stencils.py),
# the math functions and the required functions of the compiler runtime
# (libgcc). The math functions are compiled from source with the compiler
# and the flags of the target (sources: tools/get_libm_sources.sh):
#
#   libm  picolibc, for targets with double precision FPU
#   fast  CMSIS-DSP based functions of stencils/cmsis_libm.c (faster and less
#         accurate, see there) and the remaining functions from picolibc, for
#         targets without double precision FPU: the accurate float functions
#         use double arithmetic, which is emulated in software there
#
# The toolchains are those of the image tools/cross_compiler_unix/Dockerfile.

set -eu

ALL_TARGETS="x86_64 x86 arm64 armv6 armv7 armv7thumb armv7mthumb armv7mthumb_fpv5
             armv8mthumb armv81mthumb riscv32 riscv32imafc riscv64 tricore xtensa_esp32s3"

# Configuration of a target:
#   CC        compiler, the binutils have the same prefix (versioned names
#             like i686-linux-gnu-gcc-13 are found automatically)
#   MATH      libm or fast (see above)
#   FLAGS     compiler flags of the target
#   LIBGCC    compiler flags for selecting the libgcc multilib (if unset: FLAGS)
#   LDFLAGS   flags for the linker
#   STDINC    toolchain or picolibc: C headers for the stencils, picolibc for
#             bare metal toolchains without C library
#   TAIL_JUMPS  xtensa: the tail calls of the stencils to the result_*
#             functions are made direct jumps (see compile_stencils)
#   LIBGCC_SRC  xtensa: libgcc is built from source (see build_libgcc_xtensa)
#             instead of taken from the toolchain
target_config() {
    CC= MATH=libm FLAGS= LDFLAGS= STDINC=toolchain TAIL_JUMPS= LIBGCC_SRC=
    unset LIBGCC
    case $1 in
        x86_64)
            CC=gcc
            # RIP relative addressing also for indexed data (no R_X86_64_32S)
            FLAGS="-fpie" ;;
        x86)
            CC=i686-linux-gnu-gcc ;;
        arm64)
            CC=aarch64-linux-gnu-gcc ;;
        armv6)
            CC=arm-none-eabi-gcc
            FLAGS="-march=armv6 -mfpu=vfp -mfloat-abi=hard -marm"
            LIBGCC= ;;  # Default multilib (ARM code), the armv6 one is Thumb code
        armv7)  # Cortex-A
            CC=arm-none-eabi-gcc
            FLAGS="-march=armv7-a -mfpu=neon-vfpv3 -mfloat-abi=hard -marm"
            LIBGCC= ;;
        armv7thumb)  # Cortex-A
            CC=arm-none-eabi-gcc
            FLAGS="-march=armv7-a -mfpu=neon-vfpv3 -mfloat-abi=hard -mthumb"
            LIBGCC="-march=armv7 -mfpu=vfp3 -mthumb" ;;
        armv7mthumb)  # Cortex-M4 (FPv4-SP)
            CC=arm-none-eabi-gcc MATH=fast
            FLAGS="-march=armv7e-m -mfpu=fpv4-sp-d16 -mfloat-abi=hard -mthumb" ;;
        armv7mthumb_fpv5)  # Cortex-M7 (FPv5-SP)
            CC=arm-none-eabi-gcc MATH=fast
            FLAGS="-mcpu=cortex-m7 -mfpu=fpv5-sp-d16 -mfloat-abi=hard -mthumb" ;;
        armv8mthumb)  # Cortex-M33 (FPv5-SP), e.g. RP2350
            CC=arm-none-eabi-gcc MATH=fast
            FLAGS="-mcpu=cortex-m33 -mfpu=fpv5-sp-d16 -mfloat-abi=hard -mthumb" ;;
        armv81mthumb)  # Cortex-M55 and Cortex-M85 with Helium (MVE) and double precision FPU
            CC=arm-none-eabi-gcc
            FLAGS="-mcpu=cortex-m55 -mfloat-abi=hard -mthumb" ;;
        riscv32)  # RV32GC with double precision FPU (ilp32d)
            # Bare metal toolchain: provides the libgcc multilibs of the RV32 targets
            CC=riscv64-unknown-elf-gcc STDINC=picolibc
            FLAGS="-march=rv32gc -mabi=ilp32d -mcmodel=medany -mno-relax"
            LIBGCC="-march=rv32imafdc -mabi=ilp32d"
            LDFLAGS="-m elf32lriscv" ;;  # The linker defaults to 64 bit
        riscv32imafc)  # RV32IMAFC with single precision FPU (ilp32f), e.g. ESP32-P4
            CC=riscv64-unknown-elf-gcc MATH=fast STDINC=picolibc
            FLAGS="-march=rv32imafc_zicsr_zifencei -mabi=ilp32f -mcmodel=medany -mno-relax"
            LIBGCC="-march=rv32imafc -mabi=ilp32f"
            LDFLAGS="-m elf32lriscv" ;;  # The linker defaults to 64 bit
        riscv64)
            CC=riscv64-linux-gnu-gcc
            # -mcmodel=medany: PC relative addressing, code can be located anywhere
            # -mno-relax: no linker relaxation relocations
            FLAGS="-mcmodel=medany -mno-relax" ;;
        tricore)  # AURIX TC2xx (TriCore 1.6.1)
            CC=tricore-elf-gcc MATH=fast
            # -foptimize-sibling-calls: not enabled by -O3 for TriCore, required for
            # jumps instead of calls to the result_* functions
            # --no-reloc: the assembler resolves branches to local labels itself
            # instead of emitting relocations for linker relaxation
            FLAGS="-mcpu=tc27xx -foptimize-sibling-calls -Wa,--no-reloc"
            LDFLAGS="--mcpu=tc161" ;;
        xtensa_esp32s3)  # Xtensa LX7 with single precision FPU (ESP32-S3)
            # The toolchain is specific to the core configuration of the ESP32-S3
            CC=xtensa-espressif_esp32s3_zephyr-elf-gcc MATH=fast STDINC=picolibc
            # -mabi=call0: no tail calls with the default windowed ABI (each
            # function starts with entry and returns by retw), call0 code is
            # called from the windowed runner by an ABI shim
            # -foptimize-sibling-calls: not enabled by -O3 for Xtensa
            # --no-link-relax: the assembler resolves branches and loops to
            # local labels itself instead of emitting relocations for them
            FLAGS="-mabi=call0 -foptimize-sibling-calls -Wa,--no-link-relax"
            TAIL_JUMPS=xtensa
            LIBGCC_SRC=xtensa ;;  # The libgcc of the toolchain uses the windowed ABI
        *)
            echo "Unknown target: $1 (targets: $(echo $ALL_TARGETS))" >&2
            exit 1 ;;
    esac
}

# Flags of all targets for the stencils and the math functions. The math
# functions do not set errno (-fno-math-errno, e.g. sqrtf becomes a single
# instruction on targets with FPU) and floating point exceptions are not
# used (-fno-trapping-math).
COMMON_FLAGS="-O3 -fno-pic -ffunction-sections -fno-stack-protector -fno-math-errno -fno-trapping-math"

# Functions of stencils/cmsis_libm.c
FAST_FUNCTIONS="sinf cosf tanf atanf atan2f asinf acosf expf logf powf"

# Toolchains not in PATH (Docker image or local installation)
PATH="$PATH:/opt/tricore/bin:$HOME/zephyr-sdk-1.0.1/gnu/xtensa-espressif_esp32s3_zephyr-elf/bin"

source tools/get_libm_sources.sh

find_compiler() {
    for cc in $1 $1-13 $1-12 $1-14; do
        if command -v $cc > /dev/null; then echo $cc; return; fi
    done
    echo "Compiler $1 not found" >&2
    exit 1
}

# Compiles the libm of picolibc to the archive $1/libm.a
build_libm() {
    local dir=$1/libm
    mkdir -p $dir/include

    # Configuration of picolibc, the math functions do not set errno. The
    # targets with libm have double precision FPUs: the float functions of
    # the ARM optimized routines with double arithmetic are used instead of
    # the obsolete single precision fdlibm functions (picolibc default).
    {
        echo '#pragma once'
        echo '#define __IEEE_LIBM 1'
        if [[ $MATH == libm ]]; then echo '#define __OBSOLETE_MATH 0'; fi
    } > $dir/include/picolibc.h

    # The headers of picolibc instead of those of the C library of the toolchain
    export LIBM_CC="$CC $CFLAGS -fdata-sections -nostdinc \
        -isystem $($CC -print-file-name=include) -isystem $($CC -print-file-name=include-fixed) \
        -I$dir/include -I$PICOLIBC/libc/include -I$PICOLIBC/libm/common"
    export LIBM_DIR=$dir

    printf '%s\n' $PICOLIBC/libm/common/*.c $PICOLIBC/libm/math/*.c |
        xargs -P "$(nproc)" -I{} sh -c 'f={}; d=${f%/*}; $LIBM_CC -c $f -o $LIBM_DIR/${d##*/}_$(basename $f .c).o'

    rm -f $dir/libm.a
    ${PREFIX}ar rcs $dir/libm.a $dir/*.o
}

# Compiles the CMSIS-DSP based math functions to $1/fast.o
build_fast_math() {
    local dir=$1/fast
    mkdir -p $dir
    for src in stencils/cmsis_libm.c \
               $CMSIS_DSP/Source/FastMathFunctions/arm_sin_f32.c \
               $CMSIS_DSP/Source/FastMathFunctions/arm_cos_f32.c \
               $CMSIS_DSP/Source/FastMathFunctions/arm_atan2_f32.c \
               $CMSIS_DSP/Source/CommonTables/arm_common_tables.c; do
        # __GNUC_PYTHON__ removes the dependency on the CMSIS-Core headers
        $LIBM_CC -D__GNUC_PYTHON__ -I$CMSIS_DSP/Include -I$CMSIS_DSP/PrivateInclude \
            -c $src -o $dir/$(basename $src .c).o
    done

    # Keep only the sections used by the math functions (arm_common_tables.c
    # contains the tables of all CMSIS-DSP functions)
    ${PREFIX}ld $LDFLAGS -r --gc-sections $(printf -- '-u %s ' $FAST_FUNCTIONS) $dir/*.o -o $1/fast.o
}

# Compiles build/stencils/stencils.c to $dir/stencils.o with the compiler
# command $@
compile_stencils() {
    if [[ $TAIL_JUMPS == xtensa ]]; then
        # gcc emits tail calls as the j.l macro, which the assembler expands
        # to an indirect jump (l32r + jx) to a target in another section. The
        # tail calls to the result_* functions are made direct jumps (j, 3
        # bytes, range +-128 KiB), which copapy strips (the next stencil
        # follows directly). The assembler option --no-transform would do
        # this too, but it also turns off the alignment of loops.
        "$@" -S build/stencils/stencils.c -o $dir/stencils.s
        sed -E 's/^\tj\.l\t(result_[A-Za-z0-9_]+), a[0-9]+$/\tj\t\1/' $dir/stencils.s > $dir/stencils_j.s
        "$@" -c $dir/stencils_j.s -o $dir/stencils.o
    else
        "$@" -c build/stencils/stencils.c -o $dir/stencils.o
    fi
}

# Assembles the functions of libgcc/config/xtensa/lib1funcs.S (integer and
# soft float helpers) with the flags of the target to the archive $1/libgcc/libgcc.a
build_libgcc_xtensa() {
    local dir=$1/libgcc src=$GCC_SRC/libgcc/config/xtensa
    get_libgcc_xtensa_sources
    mkdir -p $dir
    # LIB1ASMFUNCS of libgcc/config/xtensa/t-xtensa
    for func in _mulsi3 _divsi3 _modsi3 _udivsi3 _umodsi3 _umulsidi3 _clz _clrsbsi2 \
                _clzsi2 _ctzsi2 _ffssi2 _ashldi3 _ashrdi3 _lshrdi3 _bswapsi2 _bswapdi2 \
                _negsf2 _addsubsf3 _mulsf3 _divsf3 _cmpsf2 _fixsfsi _fixsfdi _fixunssfsi \
                _fixunssfdi _floatsisf _floatunsisf _sqrtf _recipsf2 _rsqrtsf2 _floatdisf \
                _floatundisf _negdf2 _addsubdf3 _muldf3 _divdf3 _cmpdf2 _fixdfsi _fixdfdi \
                _fixunsdfsi _fixunsdfdi _floatsidf _floatunsidf _floatdidf _floatundidf \
                _truncdfsf2 _extendsfdf2 _sqrt _recipdf2 _rsqrtdf2; do
        $CC $FLAGS -DL$func -I$src -c $src/lib1funcs.S -o $dir/$func.o
    done
    rm -f $dir/libgcc.a
    ${PREFIX}ar rcs $dir/libgcc.a $dir/*.o
}

build_target() {
    local target=$1 dir=build/stencils/$1 dest=src/copapy/obj/stencils_$1_O3.o
    echo "-------------- $target --------------"
    target_config $target
    CC=$(find_compiler $CC)
    PREFIX=${CC%gcc*}
    CFLAGS="$COMMON_FLAGS $FLAGS"  # Flags of the target take precedence
    mkdir -p $dir

    build_libm $dir
    local math_objs=$dir/libm/libm.a
    if [[ $MATH == fast ]]; then
        build_fast_math $dir
        # The archive members of libm are only linked for functions not
        # defined in fast.o
        math_objs="$dir/fast.o $math_objs"
    fi

    if [[ $STDINC == picolibc ]]; then
        compile_stencils $LIBM_CC
    else
        compile_stencils $CC $CFLAGS
    fi

    local libgcc
    if [[ $LIBGCC_SRC == xtensa ]]; then
        build_libgcc_xtensa $dir
        libgcc=$dir/libgcc/libgcc.a
    else
        libgcc=$($CC ${LIBGCC-$FLAGS} -print-libgcc-file-name)
    fi

    # --strip-debug: the debug information of libgcc is not used
    ${PREFIX}ld $LDFLAGS -r --strip-debug $dir/stencils.o $math_objs $libgcc -o $dest

    if [[ $LIBGCC_SRC ]]; then
        # Only a part of libgcc is built: no other function may be missing
        local undefined=$(${PREFIX}nm -u $dest | awk '{print $2}' | grep -v -E '^(result_|dummy_|ref_)' || true)
        if [[ $undefined ]]; then
            echo "Undefined functions in $dest: $undefined" >&2
            exit 1
        fi
    fi

    ${PREFIX}objdump -d -x $dest > build/stencils/stencils_$1_O3.asm
}

mkdir -p build/stencils src/copapy/obj
python3 stencils/generate_stencils.py build/stencils/stencils.c

for target in ${*:-$ALL_TARGETS}; do
    build_target $target
done
