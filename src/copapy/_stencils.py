from dataclasses import dataclass, field
from typing import Literal, Iterable, TYPE_CHECKING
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

SHF_EXECINSTR = 0x4

# Xtensa: the jump and call instructions patched by relocations are 3 bytes
# long, the relocation points to the first byte of the instruction
XTENSA_INSTRUCTION_LENGTH = 3

# Xtensa nop instructions for padding: nop.n (2 bytes) and nop (3 bytes), little endian
XTENSA_NOP_N = b'\x3d\xf0'
XTENSA_NOP = b'\xf0\x20\x00'


def _call_length(reloc: pelfy.elf_relocation, default: int) -> int:
    """Length of the call or jump instruction patched by reloc"""
    if reloc.type in DOUBLE_CALL_RELOCATIONS:
        return 8  # RISC-V auipc + jalr
    if reloc.type.startswith('R_XTENSA_'):
        return XTENSA_INSTRUCTION_LENGTH
    return default


def may_contain_xtensa_loop(code: bytes) -> bool:
    """True if Xtensa code (little endian) may contain one of the zero-overhead
    loop instructions loop, loopnez or loopgtz (BRI8 format: op0=6, n=3, m=1,
    r=8..10). All byte offsets are checked instead of decoding the instructions,
    since the code can contain alignment bytes: a false positive is possible,
    a loop is not missed."""
    return any(code[i] == 0x76 and 8 <= code[i + 1] >> 4 <= 10 for i in range(len(code) - 2))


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

    # Check if jump is the last instruction and can be striped. The jump is at
    # most 5 bytes long (x86 jmp), on RISC-V it is an auipc + jalr pair of 8
    # bytes, on Xtensa it is 3 bytes long
    jump_length = _call_length(get_last_relocation(func), 5)
    if last_instr + jump_length >= function_size or get_thumb_padding(func, last_instr):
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
    # The Xtensa assembler does not emit the relocations ordered by offset (the
    # sort is stable: relocations at the same offset keep their order)
    return sorted(relocations, key=lambda r: r.fields['r_offset'])[-1]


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
        return reloc.fields['r_offset'] - func.offset_in_section + address_field_length - instruction_lengths


def get_op_after_last_call_in_function(func: pelfy.elf_symbol) -> int:
    # Find last relocation in function
    reloc = get_last_relocation(func)
    assert reloc.bits <= 32, "Relocation segment might be larger then 32 bit"
    call_length = _call_length(reloc, 4)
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

        self.byteorder: ByteOrder = self.elf.byteorder

        self.thumb_mode = self.elf.symbols['entry_function_shell'].thumb_mode

        # Xtensa: constants and addresses are loaded by l32r from literal
        # sections (.literal.<function>), which are located in the code memory
        # before the instruction (see get_literal_sections)
        self.xtensa = self.elf.architecture == 'EM_XTENSA'
        if self.xtensa:
            assert self.byteorder == 'little', "Big endian not supported for Xtensa"

        self._relocation_cache: dict[tuple[str, bool], list[relocation_entry]] = {}
        self._literal_cache: dict[str, list[int]] = {}
        self._section_relocation_cache: dict[int, list[relocation_entry]] = {}
        self._relocations_by_section: dict[int, list[pelfy.elf_relocation]] | None = None
        self._alignment_cache: dict[str, int] = {}
        self._stencil_cache: dict[str, tuple[int, int, bytes]] = {}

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

    def is_literal_section(self, section: 'pelfy.elf_section | None') -> bool:
        """True for an Xtensa literal section (.literal.<function>)"""
        return self.xtensa and section is not None and section.name.startswith('.literal')

    def get_literal_sections(self, name: str) -> list[int]:
        """Returns the indexes of the literal sections the instructions (l32r) of a
        function or stencil load from (Xtensa only, otherwise an empty list).

        A literal section must be located in the code memory before the
        instructions that load from it, within 256 KiB. Its relocations (see
        get_section_relocations) differ for each stencil instance (e.g. the
        addresses of the variables), each instance gets its own copy."""
        if name not in self._literal_cache:
            self._literal_cache[name] = sorted({section.index for r in self.elf.symbols[name].relocations
                                                for section in (r.symbol.section,)
                                                if section is not None and self.is_literal_section(section)})
        return self._literal_cache[name]

    def get_section_relocations(self, section_index: int) -> list[relocation_entry]:
        """Returns the relocations of the data of a section (Xtensa literal
        section), the patch offsets are relative to the start of the section"""
        if section_index not in self._section_relocation_cache:
            self._section_relocation_cache[section_index] = [
                relocation_entry(target.name, target.info, target.fields['st_value'], target.fields['st_shndx'],
                                 0, 0, reloc)
                for reloc in self._raw_section_relocations(section_index)
                for target in (self.resolve_section_symbol(reloc.symbol),)]
        return self._section_relocation_cache[section_index]

    def _raw_section_relocations(self, section_index: int) -> list[pelfy.elf_relocation]:
        """Relocations applied to a section (without hint relocations)"""
        if self._relocations_by_section is None:
            self._relocations_by_section = {}
            for reloc in self.elf.get_relocations():
                if reloc.type not in HINT_RELOCATIONS:
                    self._relocations_by_section.setdefault(reloc.target_section.index, []).append(reloc)
        return self._relocations_by_section.get(section_index, [])

    def _referenced_symbols(self, name: str) -> Iterable[pelfy.elf_symbol]:
        """Symbols referenced by the relocations of a function, including the
        relocations of its literal sections (Xtensa)"""
        for reloc in self.elf.symbols[name].relocations:
            yield reloc.symbol
        for index in self.get_literal_sections(name):
            for reloc in self._raw_section_relocations(index):
                yield reloc.symbol

    def get_stencil_alignment(self, name: str) -> int:
        """Returns the required alignment of the start address of a stencil.
        Xtensa: the instructions after a zero-overhead loop instruction are
        aligned by the assembler relative to the start of the section, the
        stencil keeps the alignment of its section"""
        if name not in self._alignment_cache:
            alignment = 1
            if self.xtensa and may_contain_xtensa_loop(self.get_stencil_code(name)):
                alignment = self.get_section_alignment(self.get_symbol_section_index(name))
            self._alignment_cache[name] = alignment
        return self._alignment_cache[name]

    def get_alignment_padding(self, offset: int, alignment: int) -> bytes:
        """Returns instructions (nop) that pad code at offset to the given
        alignment. Xtensa: nop.n (2 bytes) and nop (3 bytes), a gap of 1 byte
        is padded to the next alignment boundary"""
        length = -offset % alignment
        if length == 0:
            return b''
        assert self.xtensa, "Code padding only implemented for Xtensa"
        if length == 1:
            length += alignment
        nops = length // 3 - (1 if length % 3 == 1 else 0)
        padding = XTENSA_NOP * nops + XTENSA_NOP_N * ((length - 3 * nops) // 2)
        assert len(padding) == length
        return padding

    def const_sections_from_functions(self, symbol_names: Iterable[str]) -> list[int]:
        ret: set[int] = set()

        for name in symbol_names:
            for sym in self._referenced_symbols(name):
                if sym.section and sym.section.type == 'SHT_PROGBITS' and \
                   not sym.section.fields['sh_flags'] & SHF_EXECINSTR and \
                   sym.info != 'STT_FUNC' and not sym.name.startswith(('dummy_', 'ref_')):
                    ret.add(sym.section.index)
        return list(ret)

    def get_relocations(self, symbol_name: str, stencil: bool = False) -> list[relocation_entry]:
        """Return the relocations of a stencil or function"""
        cache_key = (symbol_name, stencil)
        if cache_key not in self._relocation_cache:
            self._relocation_cache[cache_key] = self._collect_relocations(symbol_name, stencil)
        return self._relocation_cache[cache_key]

    def _collect_relocations(self, symbol_name: str, stencil: bool) -> list[relocation_entry]:
        ret: list[relocation_entry] = []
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
                ret.append(reloc_entry)
        return ret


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
        if relocation.pelfy_reloc.type == 'R_XTENSA_SLOT0_OP':
            # The patch depends on the alignment of the instruction address
            return self._derive_patch(relocation, symbol_address, function_offset, base)

        # The patches of a relocation differ only by the two addresses: they are
        # derived once for the addresses 0 and then moved to the given addresses
        templates = relocation.patch_templates.get(base)
        if templates is None:
            templates = relocation.patch_templates[base] = self._derive_patch(relocation, 0, 0, base)

        if relocation.local_branch:
            symbol_address = function_offset  # Target is relative to the patched instruction

        patches = [patch_entry(t.address + function_offset, t.value + symbol_address, t.mask, t.shift, t.encoding, t.flags)
                   for t in templates]

        # Data patched by R_ARM_ABS32 (e.g. literals) should be 4 byte aligned; not
        # checked, because the call in entry_function_shell can be unaligned

        return patches

    def _derive_patch(self, relocation: relocation_entry, symbol_address: int, function_offset: int, base: PatchFlag) -> list[patch_entry]:
        """Derives the patch instructions from the type of the relocation,
        arguments and return value like get_patch"""
        pr = relocation.pelfy_reloc

        # calculate address of the first byte to patch relative
        # to the start of the code memory:
        patch_offset = pr.fields['r_offset'] - relocation.function_offset - relocation.start + function_offset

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

        elif pr.type == 'R_XTENSA_32':
            # Literal or data word: S + A (replaces full 32 bit)
            pass

        elif pr.type == 'R_XTENSA_SLOT0_OP':
            # Operand of the instruction, the field depends on the opcode. P is
            # the address of the instruction. l32r and call0 calculate the
            # target from P rounded to 4 bytes: the runner calculates S + A - P,
            # the difference to the rounded P is subtracted from the value. This
            # requires that the code memory is 4 byte aligned.
            instr = self.elf.read_bytes(pr.target_section['sh_offset'] + pr.fields['r_offset'], XTENSA_INSTRUCTION_LENGTH)
            op0, n = instr[0] & 0xF, (instr[0] >> 4) & 0x3
            flags |= PatchFlag.PC_REL
            if op0 == 1:
                # l32r (RI16): ((S + A) - ((P + 3) & ~3)) >> 2 with imm16 in
                # bits 23..8, the literal is located before the instruction
                value -= ((patch_offset + 3) & ~3) - patch_offset
                mask = 0xFFFF00
                shift = 2
                distance = -262144
            elif op0 == 5 and n == 0:
                # call0 (CALL): ((S + A) - ((P & ~3) + 4)) >> 2 with offset in bits 23..6
                value -= (patch_offset & ~3) + 4 - patch_offset
                mask = 0xFFFFC0
                shift = 2
                distance = 524288
            elif op0 == 6 and n == 0:
                # j (CALL): (S + A) - (P + 4) with offset in bits 23..6
                value -= 4
                mask = 0xFFFFC0
                distance = 131072
            else:
                raise NotImplementedError(f"R_XTENSA_SLOT0_OP for instruction {instr.hex()} in {pr.target_section.name} "
                                          f"pointing to {pr.symbol.name} not implemented")
            if base == PatchFlag.CODE:
                # Target in the code memory: the distance is known
                offset = value - patch_offset
                if distance < 0:
                    assert distance <= offset < 0, f"l32r literal out of range ({offset}) in {pr.target_section.name}"
                else:
                    assert -distance <= offset < distance, f"Jump/call target out of range ({offset}) in {pr.target_section.name}"
                if shift:
                    assert offset % 4 == 0, f"Target not 4 byte aligned in {pr.target_section.name}"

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
        todo = list(names)
        walked: set[str] = set()
        while todo:
            name = todo.pop()
            if name not in walked:
                walked.add(name)
                for referenced in self._referenced_symbols(name):
                    sym = self.resolve_section_symbol(referenced)
                    if sym.info == 'STT_FUNC':
                        name_set.add(sym.name)
                        todo.append(sym.name)
        return name_set

    def get_type_size(self, type_name: str) -> int:
        """Returns the size of a variable type in bytes."""
        return {'int': 4, 'float': 4, 'byte': 1}[type_name]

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
