/*
 * file: coparun_baremetal.c
 * Description: Runner for bare metal targets without file system, e.g. for
 * running copapy programs in qemu-system (tools/tricore/run_qemu.sh).
 *
 * The command stream is placed in memory at COMMAND_BUFFER_ADDR by an emulator
 * or debugger (e.g. qemu -device loader). All output written to stdout/stderr
 * is captured in coparun_output. When coparun_done is reached, the output
 * and the patched code (on DUMP_CODE) can be read back by a debugger with a
 * breakpoint on coparun_done. Afterwards the return code is written to
 * EXIT_DEVICE_ADDR, which terminates qemu with it as exit code.
 *
 * Xtensa (qemu-system-xtensa -M sim, tools/xtensa/run_qemu.sh): the output
 * and the patched code (on DUMP_CODE, file coparun_dump.bin in the working
 * directory of qemu) are written by the semihosting of picolibc. qemu exits
 * by the semihosting call SYS_exit with the return code.
 *
 * Build with -DCOPARUN_BARE_METAL
 */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "runmem.h"

#ifdef __XTENSA__
#define COPARUN_SEMIHOSTING
#ifndef COMMAND_BUFFER_ADDR
#define COMMAND_BUFFER_ADDR 0x04000000  /* qemu sim (de233_fpu): system RAM at 0 to 128 MiB */
#endif
#ifndef COMMAND_BUFFER_SIZE
#define COMMAND_BUFFER_SIZE 0x200000
#endif
#define DUMP_FILE "coparun_dump.bin"

/* Window exception vectors of the picolibc crt0, which does not set VECBASE */
extern void _WindowOverflow4(void);

static void xtensa_init(void) {
    __asm__ volatile("wsr.vecbase %0; rsync" : : "r"(&_WindowOverflow4));
    __asm__ volatile("wsr.cpenable %0; rsync" : : "r"(1));  /* FPU (coprocessor 0) */
}
#endif

#ifndef COMMAND_BUFFER_ADDR
#define COMMAND_BUFFER_ADDR 0xA1300000  /* qemu tricore_testboard external RAM */
#endif

#ifndef COMMAND_BUFFER_SIZE
#define COMMAND_BUFFER_SIZE 0x100000  /* last MiB of the external RAM */
#endif

#ifndef EXIT_DEVICE_ADDR
#define EXIT_DEVICE_ADDR 0xF0000000  /* qemu tricore_testboard test device */
#endif

#ifndef OUTPUT_BUFFER_SIZE
#define OUTPUT_BUFFER_SIZE 0x40000
#endif

/* State is global to be accessible by the debugger */
runmem_t targ;

#ifdef COPARUN_SEMIHOSTING

/* The picolibc of the Zephyr SDK accesses errno by the Zephyr function z_errno_wrap */
int *z_errno_wrap(void) {
    static int errno_value;
    return &errno_value;
}

/* The calloc of picolibc (compiled for the ESP32-S3) uses muluh for the
   overflow check, which the qemu core de233_fpu does not have. The pointer is
   volatile, as GCC would replace malloc and memset by a call to calloc. */
void *calloc(size_t count, size_t size) {
    size_t bytes = count * size;
    void *volatile mem = malloc(bytes);
    if (mem) memset(mem, 0, bytes);
    return mem;
}

__attribute__((noreturn)) static void terminate(int ret) {
    fflush(stdout);
    fflush(stderr);
    /* Semihosting SYS_exit (Xtensa ISS simcall: a2 = call number, a3 = exit code) */
    register int a2 __asm__("a2") = 1;
    register int a3 __asm__("a3") = ret;
    __asm__ volatile("simcall" : "+r"(a2) : "r"(a3) : "memory");
    for (;;);
}

#else

/* Captured output is global to be accessible by the debugger */
char coparun_output[OUTPUT_BUFFER_SIZE];
volatile uint32_t coparun_output_len = 0;

/* System call used by newlib for writing to stdout/stderr */
int write(int fd, const void *buf, size_t len) {
    (void)fd;
    for (size_t i = 0; i < len && coparun_output_len < OUTPUT_BUFFER_SIZE; i++) {
        coparun_output[coparun_output_len++] = ((const char*)buf)[i];
    }
    return (int)len;
}

/* Breakpoint location for the debugger */
__attribute__((noinline)) void coparun_done(int ret) {
    __asm__ volatile("" : : "r"(ret) : "memory");
}

__attribute__((noreturn)) static void terminate(int ret) {
    fflush(stdout);
    fflush(stderr);
    coparun_done(ret);
    *(volatile uint32_t*)EXIT_DEVICE_ADDR = (uint32_t)ret;
    for (;;);
}

void _exit(int ret) {
    terminate(ret);
}

#endif

int main(void) {
#ifdef __XTENSA__
    xtensa_init();
#endif
    runmem_init(&targ);

    parse_commands(&targ, (uint8_t*)COMMAND_BUFFER_ADDR, COMMAND_BUFFER_SIZE);

#ifdef COPARUN_SEMIHOSTING
    if (targ.state_flag == STATE_FLAG_DUMP_CODE) {
        FILE *f = fopen(DUMP_FILE, "wb");
        if (!f) {
            fprintf(stderr, "Error: can not open %s\n", DUMP_FILE);
            terminate(1);
        }
        fwrite(targ.executable_memory, 1, (size_t)targ.executable_memory_len, f);
        fclose(f);
    }
#endif

    /* Error or command stream without END_COM */
    terminate(targ.state_flag <= STATE_FLAG_NONE);
    return 0;
}
