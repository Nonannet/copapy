from enum import Enum, IntEnum, IntFlag
from typing import Literal
import struct

ByteOrder = Literal['little', 'big']


def array_format(dtype: str, length: int, byteorder: ByteOrder) -> str:
    """struct format string for an array of 32 bit int or float values or of bytes"""
    return {'little': '<', 'big': '>'}[byteorder] + str(length) + {'float': 'f', 'byte': 'B'}.get(dtype, 'i')


def pack_array(values: 'tuple[int | float, ...] | list[int | float]', dtype: str, byteorder: ByteOrder) -> bytes:
    return struct.pack(array_format(dtype, len(values), byteorder), *values)

Command = Enum('Command', [('ALLOCATE_DATA', 1), ('COPY_DATA', 2),
                           ('ALLOCATE_CODE', 3), ('COPY_CODE', 4),
                           ('PATCH', 0x1000),
                           ('ENTRY_POINT', 7), ('TASK_TABLE', 8),
                           ('RUN_PROG', 64), ('READ_DATA', 65),
                           ('RUN_TASK', 66), ('STEP_TASKS', 67),
                           ('START_TASKS', 68), ('STOP_TASKS', 69), ('READ_MEM', 70), ('LIST_IO', 71),
                           ('END_COM', 256), ('FREE_MEMORY', 257), ('DUMP_CODE', 258)])
COMMAND_SIZE = 4


class PatchEncoding(IntEnum):
    """How the calculated patch value is inserted into the instruction
    (must match PATCH_ENC_* in runmem.h)"""
    BITFIELD = 0         # 32 bit word, value placed at the lowest set bit of mask
    AARCH64_ADRP = 1     # AArch64 ADRP immhi:immlo (21 bit)
    ARM_MOVW_MOVT = 2    # ARM MOVW/MOVT (A1) imm4:imm12 (16 bit)
    THUMB_MOVW_MOVT = 3  # Thumb MOVW/MOVT (T3/T1) imm4:i:imm3:imm8 (16 bit)
    THUMB_BRANCH = 4     # Thumb B.W/BL (T4/T1) S:J1:J2:imm10:imm11 (24 bit)
    RISCV_S_TYPE = 5     # RISC-V store imm[11:5|4:0] (12 bit)
    RISCV_B_TYPE = 6     # RISC-V branch imm[12|10:5|4:1|11] (13 bit)
    RISCV_J_TYPE = 7     # RISC-V jal imm[20|10:1|11|19:12] (21 bit)
    RISCV_CB_TYPE = 8    # RISC-V compressed branch imm[8|4:3|7:6|2:1|5] (9 bit, 16 bit instruction)
    RISCV_CJ_TYPE = 9    # RISC-V compressed jump imm[11|4|9:8|10|6|7|3:1|5] (12 bit, 16 bit instruction)
    TRICORE_B = 10       # TriCore B format (j, call) disp24 (24 bit)
    TRICORE_BOL = 11     # TriCore BOL format (lea, ld, st) off16 (16 bit)


class PatchFlag(IntFlag):
    """How the patch value is calculated (must match PATCH_FLAG_* in runmem.h)"""
    CODE = 0    # Value is relative to the start of the code memory
    DATA = 1    # Value is relative to the start of the data memory
    PC_REL = 2  # Subtract the address of the patched instruction
    PAGE = 4    # Round target and instruction address down to 4 KiB pages
    IN_DATA = 8  # The patched word is in the data memory (e.g. jump table), else in the code memory


class data_writer():
    def __init__(self, byteorder: ByteOrder):
        # Kind ('COM', 'INT', 'BYTE' or 'BYTES'), binary data and an info for
        # print (command name, value or length) of each written item
        self._data: list[tuple[str, bytes, object]] = []
        self.byteorder: ByteOrder = byteorder
        # Command, address, value, mask, encoding, shift, flags and a reserved byte
        self._pack_patch = struct.Struct({'little': '<', 'big': '>'}[byteorder] + 'IIiIBBBx').pack

    def copy(self) -> 'data_writer':
        cp = data_writer(self.byteorder)
        cp._data = self._data.copy()
        return cp

    def write_int(self, value: int, num_bytes: int = 4, signed: bool = False) -> None:
        self._data.append(('INT', value.to_bytes(length=num_bytes, byteorder=self.byteorder, signed=signed), value))

    def write_com(self, value: Command) -> None:
        self._data.append(('COM', value.value.to_bytes(length=COMMAND_SIZE, byteorder=self.byteorder, signed=False), value.name))

    def write_byte(self, value: int) -> None:
        self._data.append(('BYTE', bytes([value]), value))

    def write_bytes(self, value: bytes) -> None:
        self._data.append(('BYTES', value, len(value)))

    def write_patch(self, address: int, value: int, mask: int, encoding: int, shift: int, flags: int) -> None:
        """Writes a complete PATCH command"""
        self._data.append(('COM', self._pack_patch(Command.PATCH.value, address, value, mask, encoding, shift, flags), 'PATCH'))

    def write_value(self, value: int | float, num_bytes: int = 4) -> None:
        if isinstance(value, int):
            self.write_int(value, num_bytes, True)
        else:
            # 32 bit or 64 bit float
            en = {'little': '<', 'big': '>'}[self.byteorder]
            if num_bytes == 4:
                data = struct.pack(en + 'f', value)
            else:
                data = struct.pack(en + 'd', value)
            assert len(data) == num_bytes, (len(data), num_bytes)
            self.write_bytes(data)

    def print(self) -> None:
        for kind, dat, info in self._data:
            if kind == 'COM':
                print('')
            name = str(info) if kind == 'COM' else f"{kind} {info}"
            print(f"{name:18}" + ' '.join(f'{b:02X}' for b in dat))

    def get_data(self) -> bytes:
        return b''.join(dat for _, dat, _ in self._data)

    def to_file(self, path: str) -> None:
        with open(path, 'wb') as f:
            f.write(self.get_data())


class data_reader():
    def __init__(self, data: bytes | bytearray, byteorder: ByteOrder):
        self._data = data
        self._index: int = 0
        self.byteorder: ByteOrder = byteorder

    def read_int(self, num_bytes: int = 4, signed: bool = False) -> int:
        ret = int.from_bytes(self._data[self._index:self._index + num_bytes], byteorder=self.byteorder, signed=signed)
        self._index += num_bytes
        return ret

    def read_com(self) -> Command:
        com_value = int.from_bytes(self._data[self._index:self._index + COMMAND_SIZE], byteorder=self.byteorder)
        ret = Command(com_value)
        self._index += COMMAND_SIZE
        return ret

    def read_byte(self) -> int:
        ret = self._data[self._index]
        self._index += 1
        return ret

    def read_bytes(self, num_bytes: int) -> bytes | bytearray:
        ret = self._data[self._index:self._index + num_bytes]
        self._index += num_bytes
        return ret
