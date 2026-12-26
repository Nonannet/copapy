import importlib.resources

from copapy._basic_types import stencil_db_from_package


def packaged_archs() -> list[str]:
    """Architectures with a stencil object file in the package"""
    names = [f.name for f in (importlib.resources.files('copapy') / 'obj').iterdir()]
    return sorted(n[len('stencils_'):-len('_O3.o')] for n in names
                  if n.startswith('stencils_') and n.endswith('_O3.o'))


def test_final_jump_stripped():
    """The jump to the next stencil is removed if it is the last instruction,
    also on RISC-V, where it is an auipc + jalr pair"""
    archs = packaged_archs()
    assert archs
    for arch in archs:
        sdb = stencil_db_from_package(arch)
        for name in ('add_float_float', 'mul_int_int'):
            jumps = [r.target_symbol_name for r in sdb.get_relocations(name, stencil=True)
                     if r.target_symbol_name.startswith('result_')]
            assert not jumps, f"{name} of {arch} ends with a jump to {jumps[0]}"


def test_relocation_cache_complete():
    """An interrupted iteration over the relocations must not truncate
    the cached result"""
    sdb = stencil_db_from_package()
    name = next(n for n in sdb.get_sub_functions(sdb.stencil_definitions)
                if len(sdb.get_relocations(n)) > 1)
    sdb._relocation_cache.clear()
    for _ in sdb.get_relocations(name):
        break
    assert len(sdb.get_relocations(name)) == len(sdb._collect_relocations(name, False)) > 1
