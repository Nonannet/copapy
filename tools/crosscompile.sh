#!/bin/bash

set -e
set -v

mkdir -p build/stencils
SRC=build/stencils/stencils.c
STMP=build/stencils/stencils.o
MTMP=build/stencils/math.o
DEST=src/copapy/obj
OPT=O3
FLAGS="-fno-pic -ffunction-sections"
CMSIS_DSP=${CMSIS_DSP:-/opt/CMSIS-DSP}

mkdir -p $DEST

echo "Precompiled objects:"
ls /object_files/

# -------------- Compile stencils --------------

python3 stencils/generate_stencils.py $SRC

# x86_64
gcc-13 $FLAGS -$OPT -c $SRC -o $STMP
ld -r $STMP /object_files/musl_objects_x86_64.o -o $DEST/stencils_x86_64_$OPT.o

# x86 - 32 bit
i686-linux-gnu-gcc-13 $FLAGS -$OPT -c $SRC -o $STMP
i686-linux-gnu-ld -r $STMP /object_files/musl_objects_x86.o -o $DEST/stencils_x86_$OPT.o

# ARM64 linux (aarch64)
aarch64-linux-gnu-gcc-13 $FLAGS -$OPT -c $SRC -o $STMP
aarch64-linux-gnu-ld -r $STMP /object_files/musl_objects_arm64.o -o $DEST/stencils_arm64_$OPT.o

# ARMv6 hardware fp
arm-none-eabi-gcc -march=armv6 -mfpu=vfp -mfloat-abi=hard -marm $FLAGS -$OPT -c $SRC -o $STMP
LIBGCC=$(arm-none-eabi-gcc -print-libgcc-file-name)
arm-none-eabi-ld -r $STMP /object_files/musl_objects_armv6.o $LIBGCC -o $DEST/stencils_armv6_$OPT.o

# ARMv7 hardware fp for Cortex-A
arm-none-eabi-gcc -march=armv7-a -mfpu=neon-vfpv3 -mfloat-abi=hard -marm $FLAGS -$OPT -c $SRC -o $STMP
LIBGCC=$(arm-none-eabi-gcc -print-libgcc-file-name)
arm-none-eabi-ld -r $STMP /object_files/musl_objects_armv7.o $LIBGCC -o $DEST/stencils_armv7_$OPT.o

# ARMv7 Thumb for Cortex-A with hardware fp
arm-none-eabi-gcc -march=armv7-a -mfpu=neon-vfpv3 -mfloat-abi=hard -mthumb $FLAGS -$OPT -c $SRC -o $STMP
LIBGCC=$(arm-none-eabi-gcc -march=armv7 -mfpu=vfp3 -mthumb -print-libgcc-file-name)
arm-none-eabi-ld -r $STMP /object_files/musl_objects_armv7thumb.o $LIBGCC -o $DEST/stencils_armv7thumb_$OPT.o

# Armv7 Thumb for Cortex-M4 hardware fp (FPv4-SP), math functions based on CMSIS-DSP
ARM_FLAGS="-march=armv7e-m -mfpu=fpv4-sp-d16 -mfloat-abi=hard -mthumb"
arm-none-eabi-gcc $ARM_FLAGS $FLAGS -$OPT -c $SRC -o $STMP
LIBGCC=$(arm-none-eabi-gcc $ARM_FLAGS -print-libgcc-file-name)
bash tools/build_cmsis_libm.sh $CMSIS_DSP /object_files/musl_objects_armv7mthumb.o $MTMP "$ARM_FLAGS"
arm-none-eabi-ld -r $STMP $MTMP $LIBGCC -o $DEST/stencils_armv7mthumb_$OPT.o

# Armv7 Thumb for Cortex-M7 hardware fp (FPv5-SP), math functions based on CMSIS-DSP
# The MUSL objects for FPv4-SP are used, they are compatible with FPv5-SP
ARM_FLAGS="-mcpu=cortex-m7 -mfpu=fpv5-sp-d16 -mfloat-abi=hard -mthumb"
arm-none-eabi-gcc $ARM_FLAGS $FLAGS -$OPT -c $SRC -o $STMP
LIBGCC=$(arm-none-eabi-gcc $ARM_FLAGS -print-libgcc-file-name)
bash tools/build_cmsis_libm.sh $CMSIS_DSP /object_files/musl_objects_armv7mthumb.o $MTMP "$ARM_FLAGS"
arm-none-eabi-ld -r $STMP $MTMP $LIBGCC -o $DEST/stencils_armv7mthumb_fpv5_$OPT.o

# Armv8.1-M Thumb for Cortex-M55 and Cortex-M85 with Helium (MVE) and double precision FPU
ARM_FLAGS="-mcpu=cortex-m55 -mfloat-abi=hard -mthumb"
arm-none-eabi-gcc $ARM_FLAGS $FLAGS -$OPT -c $SRC -o $STMP
LIBGCC=$(arm-none-eabi-gcc $ARM_FLAGS -print-libgcc-file-name)
arm-none-eabi-ld -r $STMP /object_files/musl_objects_armv81mthumb.o $LIBGCC -o $DEST/stencils_armv81mthumb_$OPT.o

# PowerPC64LE
# powerpc64le-linux-gnu-gcc-13 $FLAGS -$OPT -c $SRC -o $DEST/stencils_ppc64le_$OPT.o

# S390x
# s390x-linux-gnu-gcc-13 $FLAGS -$OPT -c $SRC -o $DEST/stencils_s390x_$OPT.o

# Mips (Big Endian)
#mips-linux-gnu-gcc-13 $FLAGS -$OPT -c $SRC -o $DEST/stencils_mips_$OPT.o

# Mips (Little Endian)
#mipsel-linux-gnu-gcc-13 $FLAGS -$OPT -c $SRC -o $DEST/stencils_mipsel_$OPT.o

# RISC-V: -mcmodel=medany for PC relative addressing (code can be located anywhere
# in the address space), -mno-relax to avoid linker relaxation relocations
RISCV_FLAGS="-mcmodel=medany -mno-relax"

# RISC-V 32 Bit
riscv32-unknown-linux-musl-gcc $FLAGS $RISCV_FLAGS -$OPT -c $SRC -o $STMP
riscv32-unknown-linux-musl-ld -r $STMP /object_files/musl_objects_riscv32.o -o $DEST/stencils_riscv32_$OPT.o

# RISC-V 32 Bit with single precision FPU (RV32IMAFC, ilp32f ABI, e.g. ESP32-P4),
# math functions from picolibc (single precision only, MUSL uses double arithmetic)
bash tools/build_riscv32_picolibc.sh riscv32imafc

# RISC-V 64 Bit
riscv64-linux-gnu-gcc-13 $FLAGS $RISCV_FLAGS -$OPT -c $SRC -o $STMP
riscv64-linux-gnu-ld -r $STMP /object_files/musl_objects_riscv64.o -o $DEST/stencils_riscv64_$OPT.o

# TriCore (AURIX TC2xx), math functions from newlib
bash tools/tricore/build.sh stencils
