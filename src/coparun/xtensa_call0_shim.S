/*
 * file: xtensa_call0_shim.S
 * Description: Calls the code of the copapy program (call0 ABI) from the
 * runner (windowed ABI) on Xtensa targets, e.g. ESP32-S3.
 *
 * The stencils use the call0 ABI, since the windowed ABI does not support
 * tail calls. A windowed caller can not call call0 code directly: the
 * return address in a0 of the windowed call has the window increment in its
 * two upper bits and the callee has to rotate the window (entry).
 *
 * The shim is a windowed function: it allocates a window (entry), the call0
 * code uses the registers of this window (a0..a15) and the stack below its
 * stack pointer a1. a12..a15 are callee-saved with the call0 ABI, a12 holds
 * the windowed return address during the call.
 *
 * int xtensa_call0_shim(entry_point_t entry_point)
 */

    .text
    .align  4
    .global xtensa_call0_shim
    .type   xtensa_call0_shim, @function
xtensa_call0_shim:
    entry   a1, 32
    mov     a12, a0         /* windowed return address */
    callx0  a2              /* return value in a2 */
    mov     a0, a12
    retw
    .size   xtensa_call0_shim, . - xtensa_call0_shim
