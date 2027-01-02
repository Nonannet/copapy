/**
 * @file runmem.h
 * @brief Header file for runmem.c, which contains core functions of
 * the runner to receive data, code and patch instructions, perform
 * patching, and jump to the entry point of the copapy program.
 */

#ifndef RUNMEM_H
#define RUNMEM_H

#include <stdint.h>

#ifdef ENABLE_LOGGING
    #define LOG(...) printf(__VA_ARGS__)
    #define BLOG(...) printf(__VA_ARGS__)
#elif ENABLE_BASIC_LOGGING
    #define LOG(...)
    #define BLOG(...) printf(__VA_ARGS__)
#else
    #define LOG(...)
    #define BLOG(...)
#endif

/* Command opcodes used by the parser */
#define ALLOCATE_DATA     1
#define COPY_DATA         2
#define ALLOCATE_CODE     3
#define COPY_CODE         4
#define PATCH             0x1000
#define ENTRY_POINT       7
#define TASK_TABLE        8
#define RUN_PROG         64
#define READ_DATA        65
#define RUN_TASK         66
#define STEP_TASKS       67
#define START_TASKS      68
#define STOP_TASKS       69
#define READ_MEM         70
#define LIST_IO          71
#define END_COM         256
#define FREE_MEMORY     257
#define DUMP_CODE       258

/* PATCH command arguments:
 *   uint32 offs      address of the patched instruction relative to code memory
 *   int32  value     target address (S + A) relative to code or data memory
 *   uint32 mask      bit mask of the instruction field (PATCH_ENC_BITFIELD only)
 *   uint8  encoding  PATCH_ENC_*
 *   uint8  shift     right shift applied to the calculated value
 *   uint8  flags     PATCH_FLAG_*
 *   uint8  reserved
 *
 * The runner calculates the value to insert as:
 *   S = (flags & DATA ? data_memory : executable_memory) + value
 *   P = executable_memory + offs
 *   with PAGE: S and P rounded down to 4 KiB pages
 *   result = ((flags & PC_REL) ? S - P : S) >> shift
 */

/* Patch encodings: how the result is inserted into the instruction */
#define PATCH_ENC_BITFIELD        0  /* 32 bit word, result placed at the lowest set bit of mask */
#define PATCH_ENC_AARCH64_ADRP    1  /* AArch64 ADRP immhi:immlo (21 bit) */
#define PATCH_ENC_ARM_MOVW_MOVT   2  /* ARM MOVW/MOVT (A1) imm4:imm12 (16 bit) */
#define PATCH_ENC_THUMB_MOVW_MOVT 3  /* Thumb MOVW/MOVT (T3/T1) imm4:i:imm3:imm8 (16 bit) */
#define PATCH_ENC_THUMB_BRANCH    4  /* Thumb B.W/BL (T4/T1) S:J1:J2:imm10:imm11 (24 bit) */
#define PATCH_ENC_RISCV_S_TYPE    5  /* RISC-V store imm[11:5|4:0] (12 bit) */
#define PATCH_ENC_RISCV_B_TYPE    6  /* RISC-V branch imm[12|10:5|4:1|11] (13 bit) */
#define PATCH_ENC_RISCV_J_TYPE    7  /* RISC-V jal imm[20|10:1|11|19:12] (21 bit) */
#define PATCH_ENC_RISCV_CB_TYPE   8  /* RISC-V compressed branch imm[8|4:3|7:6|2:1|5] (16 bit instr.) */
#define PATCH_ENC_RISCV_CJ_TYPE   9  /* RISC-V compressed jump imm[11|4|9:8|10|6|7|3:1|5] (16 bit instr.) */
#define PATCH_ENC_TRICORE_B      10  /* TriCore B format (j, call) disp24 (24 bit) */
#define PATCH_ENC_TRICORE_BOL    11  /* TriCore BOL format (lea, ld, st) off16 (16 bit) */

/* Patch flags: how the result is calculated */
#define PATCH_FLAG_DATA   0x01  /* value is relative to data memory (else code memory) */
#define PATCH_FLAG_PC_REL 0x02  /* subtract address of the patched instruction */
#define PATCH_FLAG_PAGE   0x04  /* round target and instruction address down to 4 KiB pages */

/* Parser states: a command stream can be passed in parts to parse_commands */
#define RX_STATE_IDLE 0  /* next bytes are a command */
#define RX_STATE_DATA 1  /* next bytes are payload of COPY_DATA or COPY_CODE */

/* State flags: reason why parse_commands stopped parsing */
#define STATE_FLAG_NONE             0  /* more bytes of the command stream required */
#define STATE_FLAG_END_COM          1  /* END_COM reached */
#define STATE_FLAG_DUMP_CODE        2  /* DUMP_CODE reached */
#define STATE_FLAG_UNKNOWN_COMMAND -1
#define STATE_FLAG_MEM_DIST        -4  /* code and data memory to far apart */
#define STATE_FLAG_PATCH           -5  /* unknown patch encoding */
#define STATE_FLAG_TASK            -6  /* invalid task index or no task table */

/* Task table record; the tasks, the arguments of the task commands and
   READ_MEM are described in tasks.h */
struct task_s;

/* Entry point type */
typedef int (*entry_point_t)(void);

#ifdef _WIN64
/* Assembly wrapper to preserve RSI/RDI when calling System V ABI code from Microsoft x64 ABI */
extern int x86_64_abi_shim(entry_point_t entry_point);

static inline int call_entry_point(entry_point_t fp) {
    return x86_64_abi_shim(fp);
}
#elif defined(__XTENSA__) && !defined(__XTENSA_CALL0_ABI__)
/* The program code uses the call0 ABI, the runner the windowed ABI
   (xtensa_call0_shim.S) */
extern int xtensa_call0_shim(entry_point_t entry_point);

static inline int call_entry_point(entry_point_t fp) {
    return xtensa_call0_shim(fp);
}
#else
static inline int call_entry_point(entry_point_t fp) {
    return fp();
}
#endif

/* Struct for run-time memory state */
typedef struct runmem_s {
    uint8_t *data_memory;            // Pointer to data memory
    uint32_t data_memory_len;        // Length of data memory
    uint8_t *executable_memory;      // Pointer to executable memory
    uint32_t executable_memory_len;  // Length of executable memory
    int data_offs;                   // Offset of data memory relative to executable memory
    entry_point_t entr_point;        // Entry point function pointer
    int rx_state;                    // Parser state (RX_STATE_*)
    int state_flag;                  // Result of the last parse_commands call (STATE_FLAG_*)
    uint8_t *data_dest;              // Destination of the remaining payload in RX_STATE_DATA
    uint32_t data_size;              // Size of the remaining payload in RX_STATE_DATA
    struct task_s *tasks;            // Task table in data memory (TASK_TABLE, tasks.h)
    uint32_t task_count;             // Number of tasks
    int tasks_published;             // Publish copies of the current tick are done
    volatile int running;            // Real-time execution of the tasks started
} runmem_t;

/* Protection of the copies between task memory and the memory written and
   read by the host against the real-time execution of the tasks */
#ifdef __ZEPHYR__
#include <zephyr/irq.h>
#define RUNMEM_LOCK() unsigned int runmem_lock_key = irq_lock()
#define RUNMEM_UNLOCK() irq_unlock(runmem_lock_key)
#else
#define RUNMEM_LOCK()
#define RUNMEM_UNLOCK()
#endif

/* Function of the platform (default in runmem.c for runners without
   device I/O): writes the list of I/O channels (LIST_IO) */
void runmem_io_list(void);

/* Initialize the run-time memory state (equal to zero-initialization) */
void runmem_init(runmem_t *context);

/* Command parser: takes the next lengths bytes of the command stream and
   returns the number of bytes processed. The stream can be passed in parts
   of any size: a command with incomplete arguments is not processed, the
   remaining bytes must be passed again together with the following bytes
   (at most 20 bytes). The payload of COPY_DATA and COPY_CODE is processed
   as far as available. Parsing stops with context->state_flag set after
   END_COM, DUMP_CODE or on an error; otherwise state_flag is STATE_FLAG_NONE. */
int parse_commands(runmem_t *context, uint8_t *bytes, uint32_t lengths);

/* Free program and data memory */
void free_memory(runmem_t *context);

#endif /* RUNMEM_H */