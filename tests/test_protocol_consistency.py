"""Checks that the constants and record layouts shared by the host (Python)
and the runner (C) are defined the same on both sides."""
import re
from pathlib import Path
import pytest
from copapy import _binwrite as binw
from copapy import _serial, _tasks

ROOT = Path(__file__).resolve().parents[1]
RUNMEM_H = ROOT / 'src' / 'coparun' / 'runmem.h'
TASKS_H = ROOT / 'src' / 'coparun' / 'tasks.h'
PROTOCOL_H = ROOT / 'targets' / 'zephyr' / 'src' / 'protocol.h'
ZEPHYR_MAIN_C = ROOT / 'targets' / 'zephyr' / 'src' / 'main.c'

_C_TYPES = {'uint32_t': 'I', 'int32_t': 'i', 'uint16_t': 'H', 'int16_t': 'h', 'uint8_t': 'B', 'int8_t': 'b'}


def _strip_comments(text: str) -> str:
    return re.sub(r'/\*.*?\*/|//[^\n]*', '', text, flags=re.S)


def c_defines(path: Path, prefix: str = '') -> dict[str, int]:
    """Integer #defines of a C file whose name starts with prefix"""
    text = _strip_comments(path.read_text())
    return {name: int(val, 0) for name, val in
            re.findall(r'^\s*#define\s+(\w+)\s+(-?(?:0x[0-9A-Fa-f]+|\d+))\s*$', text, flags=re.M)
            if name.startswith(prefix)}


def c_struct(path: Path, name: str) -> list[tuple[str, str]]:
    """Fields (name, struct format) of a typedef struct, char arrays as 'Ns'"""
    text = _strip_comments(path.read_text())
    m = re.search(r'typedef\s+struct\s+\w*\s*\{([^{}]*)\}\s*' + name + r'\s*;', text, flags=re.S)
    assert m, f"{name} not found in {path.name}"
    fields = re.findall(r'(\w+)\s+(\w+)\s*(?:\[(\d+)\])?\s*;', m.group(1))
    return [(field, f'{size}s' if ctype == 'char' and size else _C_TYPES[ctype]) for ctype, field, size in fields]


def test_commands():
    other = ('PATCH_ENC_', 'PATCH_FLAG_', 'RX_STATE_', 'STATE_FLAG_')
    c_cmds = {n: v for n, v in c_defines(RUNMEM_H).items() if not n.startswith(other)}
    py_cmds = {c.name: c.value for c in binw.Command}
    assert py_cmds == c_cmds


def test_patch_encodings():
    c_enc = c_defines(RUNMEM_H, 'PATCH_ENC_')
    py_enc = {'PATCH_ENC_' + e.name: e.value for e in binw.PatchEncoding}
    assert py_enc == c_enc


def test_patch_flags():
    c_flags = c_defines(RUNMEM_H, 'PATCH_FLAG_')
    py_flags = {'PATCH_FLAG_' + f.name: f.value for f in binw.PatchFlag if f.value}  # CODE = 0 has no define
    assert py_flags == c_flags


def test_message_types():
    c_msg = c_defines(PROTOCOL_H, 'MSG_')
    del c_msg['MSG_MAX_PAYLOAD']
    py_msg = {n: v for n, v in vars(_serial).items() if n.startswith('MSG_')}
    assert py_msg == c_msg


def test_error_codes():
    c_err = c_defines(PROTOCOL_H, 'ERR_')
    assert set(_serial.ERRORS) == set(c_err.values())
    for name, code in c_err.items():
        assert _serial.ERRORS[code].replace(' ', '_') in name.lower() or name == 'ERR_CONTROL_CODE', name


def test_io_kinds():
    c_kinds = c_defines(PROTOCOL_H, 'IO_KIND_')
    py_kinds = {'IO_KIND_' + kind.upper(): i for i, kind in enumerate(_serial.IO_KINDS)}
    assert py_kinds == c_kinds


def test_control_codes():
    c_ctrl = c_defines(ZEPHYR_MAIN_C, 'CONTROL_')
    py_ctrl = {n: v for n, v in vars(_serial).items() if n.startswith('CONTROL_')}
    assert py_ctrl == c_ctrl


def test_task_fields():
    py_fields = list(zip(_tasks._TASK_FIELDS, _tasks._TASK_FORMAT, strict=True))
    assert py_fields == c_struct(TASKS_H, 'task_t')


@pytest.mark.parametrize('struct_name, py_format', [
    ('task_t', _tasks._TASK_FORMAT),
    ('copy_t', _tasks._COPY_FORMAT),
    ('io_t', _tasks._IO_FORMAT),
])
def test_record_formats(struct_name: str, py_format: str):
    assert py_format == ''.join(fmt for _, fmt in c_struct(TASKS_H, struct_name))


def test_protocol_version():
    c_ver = c_defines(PROTOCOL_H, 'PROTOCOL_')
    assert c_ver == {'PROTOCOL_MAJOR': _serial.PROTOCOL_MAJOR, 'PROTOCOL_MINOR': _serial.PROTOCOL_MINOR}


def test_info_fields():
    py_fields = [(n, f) for n, f in zip(_serial.INFO_FIELDS, re.findall(r'\d*\D', _serial.INFO_FORMAT[1:]), strict=True)]
    assert py_fields == c_struct(PROTOCOL_H, 'info_t')
