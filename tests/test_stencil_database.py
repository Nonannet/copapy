from copapy._basic_types import stencil_db_from_package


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
