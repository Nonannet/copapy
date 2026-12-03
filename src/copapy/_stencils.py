from dataclasses import dataclass, field
from typing import Generator, Literal, Iterable, TYPE_CHECKING
import struct
import platform
import os
from ._binwrite import PatchEncoding, PatchFlag

if TYPE_CHECKING:
    import pelfy
else:
    try:
        from ._vendor import pelfy
    except ImportError:
        import pelfy


ByteOrder = Literal['little', 'big']


@dataclass
class relocation_entry:
    """
    A dataclass for representing a relocation entry

    Attributes:
        target_in_code: The target is a label in the code section of the
            function itself (e.g. a branch target)
        hi_reloc: For RISC-V PCREL_LO12 relocations the paired PCREL_HI20
            relocation, which defines the actual target symbol
        patch_templates: Cache of the patches for the addresses 0 by base flag
    """
    target_symbol_name: str
    target_symbol_info: str
    target_symbol_offset: int
    target_section_index: int
    function_offset: int
    start: int
    pelfy_reloc: pelfy.elf_relocation
    target_in_code: bool = False
    hi_reloc: pelfy.elf_relocation | None = None
    patch_templates: 'dict[PatchFlag, list[patch_entry]]' = field(default_factory=dict, repr=False, compare=False)

    @property
    def local_branch(self) -> bool:
        """TriCore branch to a local label without symbol"""
        return self.pelfy_reloc.type in TRICORE_BRANCH_RELOCATIONS and not self.pelfy_reloc.symbol.index


# Relocations that are only hints for linker relaxation and require no patching
HINT_RELOCATIONS = ('R_RISCV_RELAX', 'R_RISCV_ALIGN', 'R_TRICORE_RELAX')

# Relocations for a call spanning two instructions (RISC-V auipc + jalr)
DOUBLE_CALL_RELOCATIONS = ('R_RISCV_CALL', 'R_RISCV_CALL_PLT')

# TriCore relative branches, for branches to local labels the assembler emits
# them without symbol and with the branch displacement as addend
TRICORE_BRANCH_RELOCATIONS = ('R_TRICORE_24REL', 'R_TRICORE_15REL')

# Absolute 32 bit addresses in data sections (e.g. switch jump tables of libgcc)
DATA_ABS32_RELOCATIONS = ('R_RISCV_32', 'R_ARM_ABS32', 'R_386_32')

SHF_EXECINSTR = 0x4


@dataclass
class patch_entry:
    """
    A dataclass for representing a patch entry. The runner calculates
    the patch value by: ((base + value) - (code + address if PC_REL)) >> shift
    with base being the start address of the code or data memory, depending
    on the DATA flag. The result is inserted into the instruction as
    specified by encoding.

    Attributes:
        address (int): Address of the patched instruction relative to the start of the code memory
            (of the patched word relative to the start of the data memory with the IN_DATA flag)
        value (int): Target address (S + A) relative to the start of the code or data memory
        mask (int): Bit-mask of the patched instruction field (only used for BITFIELD encoding)
        shift (int): Number of bits the calculated value is shifted right before encoding
        encoding (PatchEncoding): How the value is inserted into the instruction
        flags (PatchFlag): How the value is calculated
    """
    address: int
    value: int
    mask: int
    shift: int
    encoding: PatchEncoding
    flags: PatchFlag


def detect_process_arch() -> str:
    """For running the code locally in the python module
    the architecture of the current process is detected
    by this function to load the correct stencil database.
    """
    cp_target_arch = os.environ.get("CP_TARGET_ARCH")
    if cp_target_arch:
        return cp_target_arch

    bits = struct.calcsize("P") * 8
    arch = platform.machine().lower()

    if arch in ('amd64', 'x86_64'):
        arch_family = 'x86_64' if bits == 64 else 'x86'
    elif arch in ('i386', 'i686', 'x86'):
        arch_family = 'x86'
    elif arch in ('arm64', 'aarch64'):
        arch_family = 'arm64' if bits == 64 else 'armv7'
    elif 'armv7' in arch or 'armv8' in arch:
        arch_family = 'armv7'  # Treat armv8 (64 bit CPU) as armv7 for 32 bit
    elif 'armv6' in arch:
        arch_family = 'armv6'
    elif 'mips' in arch:
        arch_family = 'mips64' if bits == 64 else 'mips'
    elif 'riscv' in arch:
        arch_family = 'riscv64' if bits == 64 else 'riscv32'
    else:
        raise NotImplementedError(f"Platform {arch} with {bits} bits is not supported.")

    return arch_family


def get_return_function_type(symbol: pelfy.elf_symbol) -> str:
    if symbol.relocations:
        for reloc in reversed(symbol.relocations):
            func_name = reloc.symbol.name
            if func_name.startswith('result_'):
                return func_name[7:]
    return 'void'


def get_stencil_position(func: pelfy.elf_symbol) -> tuple[int, int]:
    start_index = 0  # There must be no prolog

    # Find last relocation in function
    last_instr = get_last_call_in_function(func)

    assert func.section, f"No code section specified for symbol {func.name}"

    # func.section.fields['sh_size'] is equivalent to func.fields['st_size']
    # expect for ARM thumb, here nop padding at the end for 4-byte alignment
    # is not included in st_size
    function_size = func.section.fields['sh_size']

    # Check if jump is the last instruction and can be striped
    if last_instr + 5 >= function_size or get_thumb_padding(func, last_instr):
        end_index = last_instr
    else:
        end_index = function_size

    return start_index, end_index


def get_thumb_padding(func: pelfy.elf_symbol, last_instr: int) -> bytes:
    """Returns the nop padding following the last jump instruction of a
    Thumb function if it is the only content after the jump, otherwise b''.

    On ARM Thumb the 4 byte jump at a 2 mod 4 offset is followed by a 2 byte
    nop to pad the function to 4 bytes. If the jump is stripped, the nop must
    be kept so that stencil lengths remain multiples of 4 (required for the
    4 byte alignment of following stencils).
    """
    if not func.thumb_mode or last_instr < 0:
        return b''
    assert func.section
    tail = func.section.data[func.offset_in_section + last_instr + 4:]
    nop = b'\x00\xbf'  # Thumb nop instruction (little endian only)
    return tail if tail == nop else b''


def get_last_relocation(func: pelfy.elf_symbol) -> pelfy.elf_relocation:
    relocations = [r for r in func.relocations if r.type not in HINT_RELOCATIONS]
    assert relocations, f'No call function in stencil function {func.name}.'
    return relocations[-1]


def get_last_call_in_function(func: pelfy.elf_symbol) -> int:
    # Find last relocation in function
    reloc = get_last_relocation(func)
    if reloc.symbol.name.startswith(('dummy_', 'ref_')):
        return -0xFFFF  # Last relocation is not a jump
    else:
        # Assume the jump/call instruction is 4 bytes long for relocations
        # with less than 32 bit and 5 bytes otherwise
        instruction_lengths = 4 if reloc.bits < 32 else 5
        address_field_length = 4
        #print(f"-> {[r.fields['r_offset'] - func.fields['st_value'] for r in func.relocations]}")
        return reloc.fields['r_offset'] - func.offset_in_section + address_field_length - instruction_lengths


def get_op_after_last_call_in_function(func: pelfy.elf_symbol) -> int:
    # Find last relocation in function
    reloc = get_last_relocation(func)
    assert reloc.bits <= 32, "Relocation segment might be larger then 32 bit"
    call_length = 8 if reloc.type in DOUBLE_CALL_RELOCATIONS else 4
    return reloc.fields['r_offset'] - func.offset_in_section + call_length


def add_sign_int32(value: int) -> int:
    """Convert a 32-bit unsigned integer to a signed integer."""
    return value - 0x100000000 if value > 0x7FFFFFFF else value


class stencil_database():
    """A class for loading and querying a stencil database from an ELF object file

    Attributes:
        stencil_definitions (dict[str, str]): dictionary of function names and their return types
        var_size (dict[str, int]): dictionary of object names and their sizes
        byteorder (ByteOrder): byte order of the ELF file
        elf (elf_file): the loaded ELF file
        thumb_mode (bool): entry_function_shell in ARM thumb mode
    """

    def __init__(self, obj_file: str | bytes):
        """Load the stencil database from an ELF object file

        Arguments:
            obj_file: path to the ELF object file or bytes of the ELF object file
        """
        if isinstance(obj_file, str):
            self.elf = pelfy.open_elf_file(obj_file)
        else:
            self.elf = pelfy.elf_file(obj_file)

        self.stencil_definitions = {s.name: get_return_function_type(s)
                                    for s in self.elf.symbols
                                    if s.info == 'STT_FUNC'}

        #self.data = {s.name: strip_function(s)
        #             for s in self.elf.symbols
        #             if s.info == 'STT_FUNC'}

        #self.var_size = {s.name: s.fields['st_size']
        #                 for s in self.elf.symbols
        #                 if s.info == 'STT_OBJECT'}
        self.byteorder: ByteOrder = self.elf.byteorder

        self.thumb_mode = self.elf.symbols['entry_function_shell'].thumb_mode

        #for name in self.function_definitions.keys():
        #    sym = self.elf.symbols[name]
        #    sym.relocations
        #    self.elf.symbols[name].data

        self._relocation_cache: dict[tuple[str, bool], list[relocation_entry]] = {}
        self._stencil_cache: dict[str, tuple[int, int, bytes]] = {}
        self._data_relocations: 'dict[int, list[pelfy.elf_relocation]] | None' = None

        # Functions by code section index (with -ffunction-sections each
        # function has its own section)
        self._section_functions = {s.section.index: s for s in self.elf.symbols
                                   if s.info == 'STT_FUNC' and s.section and s.fields['st_value'] == 0}

    def resolve_section_symbol(self, symbol: pelfy.elf_symbol) -> pelfy.elf_symbol:
        """Returns for a section symbol of a code section the function located at the
        start of the section (e.g. calls to static functions are relocated relative
        to the section symbol), otherwise the symbol itself"""
        if symbol.info == 'STT_SECTION' and symbol.section and symbol.section.index in self._section_functions:
            return self._section_functions[symbol.section.index]
        return symbol

    def const_sections_from_functions(self, symbol_names: Iterable[str]) -> list[int]:
        ret: set[int] = set()

        for name in symbol_names:
            for reloc in self.elf.symbols[name].relocations:
                sym = reloc.symbol
                if sym.section and sym.section.type == 'SHT_PROGBITS' and \
                   not sym.section.fields['sh_flags'] & SHF_EXECINSTR and \
                   sym.info != 'STT_FUNC' and not sym.name.startswith(('dummy_', 'ref_')):
                    ret.add(sym.section.index)
        return list(ret)

    def get_data_relocations(self, section_index: int) -> list[tuple[int, int, int]]:
        """Absolute 32 bit addresses in a data section, e.g. the entries of a
        switch jump table pointing to labels in a code section

        Arguments:
            section_index: Index of the data section

        Returns:
            List of (offset in the data section, index of the target section,
            target offset in that section)
        """
        if self._data_relocations is None:
            self._data_relocations = {}
            for reloc in self.elf.get_relocations():
                if not reloc.target_section.fields['sh_flags'] & SHF_EXECINSTR:
                    self._data_relocations.setdefault(reloc.target_section.index, []).append(reloc)

        ret: list[tuple[int, int, int]] = []
        for reloc in self._data_relocations.get(section_index, []):
            section_name = reloc.target_section.name
            if reloc.type not in DATA_ABS32_RELOCATIONS:
                raise NotImplementedError(f"Relocation type {reloc.type} in data section {section_name} not implemented")
            target = reloc.symbol
            assert target.section, f"Undefined symbol {target.name} referenced in data section {section_name}"
            ret.append((reloc.fields['r_offset'], target.section.index, target.fields['st_value'] + reloc.fields['r_addend']))
        return ret

    def get_relocations(self, symbol_name: str, stencil: bool = False) -> Generator[relocation_entry, None, None]:
        cache_key = (symbol_name, stencil)
        if cache_key in self._relocation_cache:
            # cache hit:
            for reloc_entry in self._relocation_cache[cache_key]:
                yield reloc_entry
            return

        # cache miss:
        cache: list[relocation_entry] = []
        self._relocation_cache[cache_key] = cache

        symbol = self.elf.symbols[symbol_name]
        if stencil:
            start_index, end_index = get_stencil_position(symbol)
        else:
            start_index = 0
            end_index = symbol.fields['st_size']

        for reloc in symbol.relocations:
            if reloc.type in HINT_RELOCATIONS:
                continue

            # address to fist byte to patch relative to the start of the symbol
            patch_offset = reloc.fields['r_offset'] - symbol.offset_in_section - start_index

            if patch_offset < end_index - start_index:  # Exclude the call to the result_* function
                hi_reloc = None
                target = self.resolve_section_symbol(reloc.symbol)
                if reloc.type.startswith('R_RISCV_PCREL_LO12'):
                    # The symbol of a PCREL_LO12 relocation is the label of the auipc
                    # instruction, the actual target is defined by its PCREL_HI20 relocation
                    hi_reloc = next(r for r in symbol.relocations
                                    if r.fields['r_offset'] == target.fields['st_value'] and r.type not in HINT_RELOCATIONS)
                    if hi_reloc.type != 'R_RISCV_PCREL_HI20':
                        raise NotImplementedError(f"{reloc.type} paired with {hi_reloc.type} in {symbol_name} not implemented")
                    target = hi_reloc.symbol

                target_in_code = target.info != 'STT_FUNC' and target.fields['st_shndx'] == symbol.fields['st_shndx']

                reloc_entry = relocation_entry(target.name,
                                       target.info,
                                       target.fields['st_value'],  # LSB on ARM indicates thumb mode
                                       target.fields['st_shndx'],
                                       symbol.offset_in_section,
                                       start_index,
                                       reloc,
                                       target_in_code,
                                       hi_reloc)
                cache.append(reloc_entry)
                yield reloc_entry


    def get_patch(self, relocation: relocation_entry, symbol_address: int, function_offset: int, base: PatchFlag) -> list[patch_entry]:
        """Return the patch instructions for a provided relocation

        Arguments:
            relocation: relocation entry
            symbol_address: address of the target symbol relative to the
                start of the code or data memory (selected by base)
            function_offset: address of the first byte of the function
                the patch is applied to, relative to the start of the code memory
            base: PatchFlag.CODE if the target symbol is located in the
                code memory, PatchFlag.DATA if it is located in the data memory

        Returns:
            patch_entry list: patch instructions for the runner (a relocation
                can span more than one instruction)
        """
        # The patches of a relocation differ only by the two addresses: they are
        # derived once for the addresses 0 and then moved to the given addresses
        templates = relocation.patch_templates.get(base)
        if templates is None:
            templates = relocation.patch_templates[base] = self._derive_patch(relocation, 0, 0, base)

        if relocation.local_branch:
            symbol_address = function_offset  # Target is relative to the patched instruction

        patches = [patch_entry(t.address + function_offset, t.value + symbol_address, t.mask, t.shift, t.encoding, t.flags)
                   for t in templates]

        # This might be caused by the call in entry_function_shell if not aligned
        #assert not patches[0].address % 4 or not relocation.pelfy_reloc.type.endswith('_ABS32'), \
        #    'R_ARM_ABS32 patched data like literals needs to be 4 Byte aligned'

        return patches

    def _derive_patch(self, relocation: relocation_entry, symbol_address: int, function_offset: int, base: PatchFlag) -> list[patch_entry]:
        """Derives the patch instructions from the type of the relocation,
        arguments and return value like get_patch"""
        pr = relocation.pelfy_reloc

        # calculate address of the first byte to patch relative
        # to the start of the code memory:
        patch_offset = pr.fields['r_offset'] - relocation.function_offset - relocation.start + function_offset
        #print(f"xx {pr.fields['r_offset'] - relocation.function_offset} {relocation.target_symbol_name=} {pr.fields['r_offset']=} {relocation.function_offset=} {relocation.start=} {function_offset=}")

        # S + A, the runner adds the start address of the code or data memory
        value = symbol_address + add_sign_int32(pr.fields['r_addend'])
        mask = 0xFFFFFFFF  # 32 bit
        shift = 0
        encoding = PatchEncoding.BITFIELD
        flags = base

        if relocation.local_branch:
            # Branch to a local label: the addend is the displacement (S + A - P = A)
            value = patch_offset + add_sign_int32(pr.fields['r_addend'])

        if relocation.hi_reloc:
            # RISC-V PCREL_LO12: S + A - P with S + A and P from the paired
            # PCREL_HI20 relocation (auipc), P is moved to the auipc address
            # by adding the distance between the two instructions to value
            hi = relocation.hi_reloc
            value = symbol_address + add_sign_int32(hi.fields['r_addend']) + pr.fields['r_offset'] - hi.fields['r_offset']
            flags |= PatchFlag.PC_REL

        #print("------- reloc ", pr.type, pr.target_section.name, pr.symbol.name)

        if pr.type.endswith('64_PC32') or pr.type.endswith('64_PLT32') or pr.type == 'R_386_PC32':
            # R_X86_64_PC32, R_X86_64_PLT32 & R_386_PC32
            # S + A - P
            flags |= PatchFlag.PC_REL

        elif pr.type == 'R_386_32':
            # S + A
            pass

        elif pr.type.endswith('_ARM_JUMP24') or pr.type.endswith('_ARM_CALL'):
            # R_ARM_JUMP24 & R_ARM_CALL
            # ((S + A) - P) >> 2
            mask = 0xffffff  # 24 bit
            shift = 2
            flags |= PatchFlag.PC_REL

        elif pr.type.endswith('_CALL26') or pr.type.endswith('_JUMP26'):
            # R_AARCH64_CALL26 & R_AARCH64_JUMP26
            # ((S + A) - P) >> 2
            assert pr.file.byteorder == 'little', "Big endian not supported for ARM64"
            mask = 0x3ffffff  # 26 bit (1<<26)-1
            shift = 2
            flags |= PatchFlag.PC_REL

        elif pr.type.endswith('_ADR_PREL_PG_HI21'):
            # R_AARCH64_ADR_PREL_PG_HI21
            # (Page(S + A) - Page(P)) >> 12
            assert pr.file.byteorder == 'little', "Big endian not supported for ARM64"
            encoding = PatchEncoding.AARCH64_ADRP
            shift = 12
            flags |= PatchFlag.PC_REL | PatchFlag.PAGE

        elif pr.type.endswith('_LDST32_ABS_LO12_NC'):
            # R_AARCH64_LDST32_ABS_LO12_NC
            # ((S + A) & 0xFFF) >> 2
            mask = 0b00_1111_1111_1100_0000_0000
            shift = 2

        elif pr.type.endswith('_ADD_ABS_LO12_NC'):
            # R_AARCH64_ADD_ABS_LO12_NC
            # (S + A) & 0xFFF
            mask = 0b11_1111_1111_1100_0000_0000

        elif pr.type.endswith('_LDST64_ABS_LO12_NC'):
            # R_AARCH64_LDST64_ABS_LO12_NC
            # ((S + A) & 0xFFF) >> 3
            mask = 0b00_0111_1111_1100_0000_0000
            shift = 3

        elif pr.type.endswith('_LDST128_ABS_LO12_NC'):
            # R_AARCH64_LDST128_ABS_LO12_NC (e.g. vector constants)
            # ((S + A) & 0xFFF) >> 4
            mask = 0b00_0011_1111_1100_0000_0000
            shift = 4

        elif pr.type == 'R_ARM_MOVW_ABS_NC':
            # (S + A) & 0xFFFF
            encoding = PatchEncoding.ARM_MOVW_MOVT

        elif pr.type == 'R_ARM_MOVT_ABS':
            # ((S + A) >> 16) & 0xFFFF
            encoding = PatchEncoding.ARM_MOVW_MOVT
            shift = 16

        elif pr.type.endswith('_ABS32'):
            # R_ARM_ABS32
            # S + A (replaces full 32 bit)
            pass

        elif pr.type.endswith('_THM_JUMP24') or pr.type.endswith('_THM_CALL'):
            # R_ARM_THM_JUMP24 & R_ARM_THM_CALL
            # ((S + A) - P) >> 1
            encoding = PatchEncoding.THUMB_BRANCH
            shift = 1
            flags |= PatchFlag.PC_REL

        elif pr.type == 'R_ARM_THM_MOVW_ABS_NC':
            # (S + A) & 0xFFFF
            encoding = PatchEncoding.THUMB_MOVW_MOVT

        elif pr.type == 'R_ARM_THM_MOVT_ABS':
            # ((S + A) >> 16) & 0xFFFF
            encoding = PatchEncoding.THUMB_MOVW_MOVT
            shift = 16

        elif pr.type in ('R_RISCV_HI20', 'R_RISCV_PCREL_HI20'):
            # lui/auipc: ((S + A [- P]) + 0x800) >> 12
            # (+0x800 compensates the sign extension of the following 12 bit immediate)
            mask = 0xFFFFF000
            shift = 12
            value += 0x800
            if pr.type == 'R_RISCV_PCREL_HI20':
                flags |= PatchFlag.PC_REL

        elif pr.type in ('R_RISCV_LO12_I', 'R_RISCV_PCREL_LO12_I'):
            # I-type: (S + A [- P]) & 0xFFF
            mask = 0xFFF00000

        elif pr.type in ('R_RISCV_LO12_S', 'R_RISCV_PCREL_LO12_S'):
            # S-type: (S + A [- P]) & 0xFFF
            encoding = PatchEncoding.RISCV_S_TYPE

        elif pr.type in DOUBLE_CALL_RELOCATIONS:
            # auipc + jalr: S + A - P, split like PCREL_HI20 and PCREL_LO12_I
            # with P of the jalr instruction moved to the auipc address
            flags |= PatchFlag.PC_REL
            return [patch_entry(patch_offset, value + 0x800, 0xFFFFF000, 12, PatchEncoding.BITFIELD, flags),
                    patch_entry(patch_offset + 4, value + 4, 0xFFF00000, 0, PatchEncoding.BITFIELD, flags)]

        elif pr.type == 'R_RISCV_BRANCH':
            # S + A - P
            encoding = PatchEncoding.RISCV_B_TYPE
            flags |= PatchFlag.PC_REL

        elif pr.type == 'R_RISCV_JAL':
            # S + A - P
            encoding = PatchEncoding.RISCV_J_TYPE
            flags |= PatchFlag.PC_REL

        elif pr.type == 'R_RISCV_RVC_BRANCH':
            # S + A - P
            encoding = PatchEncoding.RISCV_CB_TYPE
            flags |= PatchFlag.PC_REL

        elif pr.type == 'R_RISCV_RVC_JUMP':
            # S + A - P
            encoding = PatchEncoding.RISCV_CJ_TYPE
            flags |= PatchFlag.PC_REL

        elif pr.type == 'R_TRICORE_24REL':
            # j/call (B format): (S + A - P) >> 1
            encoding = PatchEncoding.TRICORE_B
            shift = 1
            flags |= PatchFlag.PC_REL

        elif pr.type == 'R_TRICORE_15REL':
            # Conditional branch (BRC/BRN/BRR format): (S + A - P) >> 1
            mask = 0x7FFF0000
            shift = 1
            flags |= PatchFlag.PC_REL

        elif pr.type == 'R_TRICORE_HIADJ':
            # movh.a/addih (RLC format): ((S + A) + 0x8000) >> 16
            # (+0x8000 compensates the sign extension of the following 16 bit offset)
            mask = 0x0FFFF000
            shift = 16
            value += 0x8000

        elif pr.type == 'R_TRICORE_LO2':
            # lea/ld/st (BOL format): (S + A) & 0xFFFF
            encoding = PatchEncoding.TRICORE_BOL

        else:
            raise NotImplementedError(f"Relocation type {pr.type} in {relocation.pelfy_reloc.target_section.name} pointing to {relocation.pelfy_reloc.symbol.name} not implemented")

        return [patch_entry(patch_offset, value, mask, shift, encoding, flags)]

    def get_stencil_code(self, name: str) -> bytes:
        """Return the striped function code for a provided function name

        Arguments:
            name: function name

        Returns:
            Striped function code
        """
        if name in self._stencil_cache:
            start_index, lengths, padding = self._stencil_cache[name]
        else:
            func = self.elf.symbols[name]
            start_stencil, end_stencil = get_stencil_position(func)
            assert func.section

            start_index = func.offset_in_file + start_stencil
            lengths = end_stencil - start_stencil
            padding = get_thumb_padding(func, end_stencil)
            self._stencil_cache[name] = (start_index, lengths, padding)

        return self.elf.read_bytes(start_index, lengths) + padding

    def get_sub_functions(self, names: Iterable[str]) -> set[str]:
        """Return recursively all functions called by stencils or by other functions
        Arguments:
            names: function or stencil names

        Returns:
            set of all sub function names
        """
        name_set: set[str] = set()
        for name in names:
            #print('- get_sub_functions: ', name)
            if name not in name_set:
                #print('||||', name)
                # assert name in self.elf.symbols, f"Stencil {name} not found" <-- see: https://github.com/Nonannet/pelfy/issues/1
                func = self.elf.symbols[name]
                for r in func.relocations:
                    sym = self.resolve_section_symbol(r.symbol)
                    if sym.info == 'STT_FUNC':
                        #print('    ', sym.name, sym.section.type)
                        name_set.add(sym.name)
                        name_set |= self.get_sub_functions([sym.name])
        return name_set

    def get_type_size(self, type_name: str) -> int:
        """Returns the size of a variable type in bytes."""
        return {'int': 4, 'float': 4, 'byte': 1}[type_name]

    def get_symbol_size(self, name: str) -> int:
        """Returns the size of a specified symbol name."""
        return self.elf.symbols[name].fields['st_size']

    def get_symbol_offset(self, name: str) -> int:
        """Returns the offset of a specified symbol in the section."""
        return self.elf.symbols[name].offset_in_section

    def get_symbol_section_index(self, name: str) -> int:
        """Returns the section index for a specified symbol name."""
        return self.elf.symbols[name].fields['st_shndx']

    def get_section_size(self, index: int) -> int:
        """Returns the size of a section specified by index."""
        return self.elf.sections[index].fields['sh_size']

    def get_section_alignment(self, index: int) -> int:
        """Returns the required alignment of a section specified by index."""
        return self.elf.sections[index].fields['sh_addralign']

    def get_section_data(self, index: int) -> bytes:
        """Returns the data of a section specified by index."""
        return self.elf.sections[index].data

    def get_function_code(self, name: str, part: Literal['full', 'start', 'end'] = 'full') -> bytes:
        """Returns machine code for a specified function name.

        Arguments:
            name: function name
            part: part of the function to return ('full', 'start', 'end')

        Returns:
            Machine code bytes of the specified part of the function
        """
        func = self.elf.symbols[name]
        assert func.info == 'STT_FUNC', f"{name} is not a function"

        if part == 'start':
            index = get_last_call_in_function(func)
            return func.data[:index]
        elif part == 'end':
            index = get_op_after_last_call_in_function(func)
            return func.data[index:]
        else:
            return func.data
