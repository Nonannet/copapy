/*
 * file: protocol.h
 * Description: Messages from the runner to the host (backchannel), see
 * docs/source/runner_transfer.md. All output of the runner, including the
 * text written to stdout, is sent in messages (integers little endian):
 *
 *   uint8   sync byte MSG_SYNC (never part of ASCII text)
 *   uint8   message type MSG_*
 *   uint8   length n of the payload (0..255)
 *   uint8   header check: type ^ length ^ 0xFF
 *   n bytes payload
 *   uint16  CRC-16/XMODEM of type, length, header check and payload
 *
 * Messages are only sent by the main thread.
 */

#ifndef PROTOCOL_H
#define PROTOCOL_H

#include <stdint.h>

#define MSG_SYNC        0xCA
#define MSG_MAX_PAYLOAD 255

/* Version of the protocol, including the command stream (runmem.h, tasks.h):
   the major version is increased by changes that break the compatibility
   with older hosts or runners, the minor version by additions */
#define PROTOCOL_MAJOR 2
#define PROTOCOL_MINOR 0

/* Message types and their payload */
#define MSG_READY    0x01  /* info_t: runner started */
#define MSG_DONE     0x02  /* int8 state flag of the parser: stream frame processed */
#define MSG_ERROR    0x03  /* uint8 ERR_*: frame not processed */
#define MSG_CONTROL  0x04  /* uint8 control code: control frame executed */
#define MSG_DATA     0x05  /* data memory read by READ_MEM (part) */
#define MSG_TEXT     0x06  /* text output of the runner (part, lines end with '\n') */
#define MSG_IO       0x07  /* uint16 channel, uint8 IO_KIND_*, name: I/O channel (LIST_IO) */
#define MSG_INFO     0x08  /* info_t: answer to CONTROL_INFO */

/* Error codes of MSG_ERROR */
#define ERR_TIMEOUT         1  /* frame incomplete, can be sent again */
#define ERR_CHECKSUM        2  /* CRC of the frame wrong, can be sent again */
#define ERR_FRAME_TOO_LARGE 3
#define ERR_CONTROL_CODE    4  /* unknown control code */

/* I/O channel kinds of MSG_IO */
#define IO_KIND_GPIO_IN    0
#define IO_KIND_GPIO_OUT   1
#define IO_KIND_PWM_OUT    2
#define IO_KIND_ENCODER_IN 3
#define IO_KIND_ADC_IN     4

/* Description of the runner (payload of MSG_READY and MSG_INFO), fields
   may be appended by a minor version. The strings are padded with zeros, a
   string of the full length has no terminating zero. */
typedef struct info_s {
    uint16_t protocol_major;
    uint16_t protocol_minor;
    uint32_t tick_us;        /* tick of the real-time execution in us */
    uint32_t frame_size;     /* CONFIG_COPARUN_MAX_FRAME_SIZE */
    char arch[24];           /* architecture of the stencils, e.g. armv7mthumb_fpv5 */
    char board[32];          /* CONFIG_BOARD, e.g. teensy41 */
} info_t;

/* Sends a message with a payload of at most MSG_MAX_PAYLOAD bytes; pending
   text output is sent before */
void send_message(uint8_t type, const void *payload, uint32_t len);

#endif /* PROTOCOL_H */
