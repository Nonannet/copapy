# This script generates the source md-files for all classes and functions for the docs

import ast
import importlib
import inspect
import fnmatch
from io import TextIOWrapper
import os
import argparse


def write_manual(f: TextIOWrapper, doc_files: list[str], title: str) -> None:
    write_dochtree(f, title, doc_files)


def write_classes(f: TextIOWrapper, patterns: list[str], module_name: str, title: str, description: str = '', exclude: list[str] = [], api_dir: str = 'api') -> None:
    """Write the classes to the file."""
    module = importlib.import_module(module_name)

    classes = [
        (name, obj) for name, obj in inspect.getmembers(module, inspect.isclass)
        if (any(fnmatch.fnmatch(name, pat) for pat in patterns if name not in exclude) and
            obj.__doc__ and '(Automatic generated stub)' not in obj.__doc__)
    ]

    if description:
        f.write(f'{description}\n\n')

    write_dochtree(f, title, [name for name, _ in classes])

    for cls, obj in classes:
        # Members inherited from builtin bases (e.g. int for State) are not documented
        builtin_bases = ', '.join(c.__name__ for c in obj.__mro__ if c.__module__ == 'builtins')
        with open(f'{api_dir}/{cls}.md', 'w') as f2:
            f2.write(f'# {module_name}.{cls}\n')
            f2.write('```{eval-rst}\n')
            f2.write(f'.. autoclass:: {module_name}.{cls}\n')
            f2.write('   :members:\n')
            f2.write('   :undoc-members:\n')
            f2.write('   :show-inheritance:\n')
            f2.write(f'   :inherited-members: {builtin_bases}\n')
            f2.write('```\n\n')


def write_functions(f: TextIOWrapper, patterns: list[str], module_name: str, title: str, description: str = '', exclude: list[str] = [], path_patterns: list[str] = ['*'], api_dir: str = 'api') -> None:
    """Write the classes to the file."""
    module = importlib.import_module(module_name)

    functions: list[str] = []
    for name, fu in inspect.getmembers(module, inspect.isfunction):
        if (any(fnmatch.fnmatch(name, pat) for pat in patterns if name not in exclude)):
            path = inspect.getfile(fu)
            if any(fnmatch.fnmatch(path, pat) for pat in path_patterns):
                functions.append(name)


    if description:
        f.write(f'{description}\n\n')

    write_dochtree(f, title, functions)

    for func in functions:
        if not func.startswith('_'):
            with open(f'{api_dir}/{func}.md', 'w') as f2:
                f2.write(f'# {module_name}.{func}\n')
                f2.write('```{eval-rst}\n')
                f2.write(f'.. autofunction:: {module_name}.{func}\n')
                f2.write('```\n\n')


def _type_definitions(module_name: str) -> dict[str, tuple[str, str]]:
    """Source text of the value and the docstring of each module level
    assignment of a module"""
    module = importlib.import_module(module_name)
    source = inspect.getsource(module)
    body = ast.parse(source).body
    defs: dict[str, tuple[str, str]] = {}
    for i, node in enumerate(body):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
            name, value = node.target.id, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name, value = node.targets[0].id, node.value
        else:
            continue
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            value_text = value.value  # Alias as forward reference string
        else:
            value_text = ast.get_source_segment(source, value) or ''
        doc = ''
        if i + 1 < len(body):
            nxt = body[i + 1]
            if isinstance(nxt, ast.Expr) and isinstance(nxt.value, ast.Constant) and isinstance(nxt.value.value, str):
                doc = inspect.cleandoc(nxt.value.value)
        defs[name] = (value_text, doc)
    return defs


def write_types(f: TextIOWrapper, module_name: str, title: str, api_dir: str = 'api') -> None:
    """Write all types of a typing module (listed in __all__) on one page."""
    module = importlib.import_module(module_name)
    page = module_name.rsplit('.', 1)[-1]

    write_dochtree(f, title, [page])

    # Collect the definitions from the private modules the types are imported from
    package = module_name.rsplit('.', 1)[0]
    defs: dict[str, tuple[str, str]] = {}
    for node in ast.parse(inspect.getsource(module)).body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            defs.update(_type_definitions(f'{package}.{node.module}'))

    with open(f'{api_dir}/{page}.md', 'w') as f2:
        f2.write(f'# {module_name}\n')
        f2.write('```{eval-rst}\n')
        f2.write(f'.. automodule:: {module_name}\n\n')
        for name in module.__all__:
            obj = getattr(module, name)
            if inspect.isclass(obj):
                f2.write(f'.. autoclass:: {module_name}.{name}\n')
                f2.write('   :no-index:\n\n')
                continue
            value_text, doc = defs.get(name, ('', ''))
            f2.write(f'.. py:data:: {module_name}.{name}\n')
            if value_text:
                f2.write(f'   :value: {value_text}\n')
            f2.write('\n')
            for line in doc.splitlines():
                f2.write(f'   {line}\n' if line else '\n')
            f2.write('\n')
        f2.write('```\n\n')


def write_dochtree(f: TextIOWrapper, title: str, items: list[str]):
    f.write('```{toctree}\n')
    f.write(':maxdepth: 1\n')
    f.write(f':caption: {title}:\n')
    #f.write(':hidden:\n')
    for text in items:
        if not text.startswith('_'):
            f.write(f"{text}\n")
    f.write('```\n\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate class and function documentation')
    parser.add_argument('--api-dir', type=str, default='docs/source/api', help='Output directory for API documentation (default: api)')
    args = parser.parse_args()

    api_dir = args.api_dir

    # Ensure the output directory exists
    os.makedirs(api_dir, exist_ok=True)

    with open(f'{api_dir}/index.md', 'w') as f:
        f.write('# User API\n\n')

        state_machine_classes = ['StateMachine', 'State', 'after']

        write_classes(f, ['*'], 'copapy', title='Classes', exclude=state_machine_classes, api_dir=api_dir)

        write_functions(f, ['*'], 'copapy', title='General functions', path_patterns=['*_autograd.py', '*_basic_types.py', '*_target.py', '*_sorting.py', '*_flow.py'], api_dir=api_dir)

        write_functions(f, ['*'], 'copapy', title='Type conversion functions', path_patterns=['*_casts*'], api_dir=api_dir)

        write_functions(f, ['*'], 'copapy', title='Math functions', path_patterns=['*_math*'], exclude=['get_42'], api_dir=api_dir)

        write_functions(f, ['*'], 'copapy', title='Vector functions', path_patterns=['*_vectors*'], api_dir=api_dir)

        write_functions(f, ['*'], 'copapy', title='Tensor/Matrix functions', path_patterns=['*_tensors*'], api_dir=api_dir)

        write_functions(f, ['*'], 'copapy', title='Logic functions', path_patterns=['*_logic*'], api_dir=api_dir)

        write_classes(f, state_machine_classes, 'copapy', title='State machines', api_dir=api_dir)

        write_functions(f, ['*'], 'copapy', title='Interpolation functions', path_patterns=['*_interp*'], api_dir=api_dir)

        write_functions(f, ['*'], 'copapy', title='Linear algebra functions', path_patterns=['*_linalg*'], api_dir=api_dir)

        write_functions(f, ['*'], 'copapy.nn', title='ANN functions', path_patterns=['*_nn.py'], api_dir=api_dir)

        write_functions(f, ['*'], 'copapy.filters', title='Filter functions', path_patterns=['*_filters.py'], api_dir=api_dir)

        write_functions(f, ['*'], 'copapy.windows', title='Window functions', path_patterns=['*_windows.py'], api_dir=api_dir)

        write_functions(f, ['*'], 'copapy.fft', title='Fourier transforms', path_patterns=['*_fft.py'], api_dir=api_dir)

        write_functions(f, ['*'], 'copapy.controller', title='Controller functions', path_patterns=['*_controller.py'], api_dir=api_dir)

        write_types(f, 'copapy.typing', title='Types', api_dir=api_dir)

    with open(f'{api_dir}/backend.md', 'w') as f:
        f.write('# Backend\n\n')
        write_classes(f, ['*'], 'copapy.backend', title='Classes', api_dir=api_dir)

        write_functions(f, ['*'], 'copapy.backend', title='Functions', api_dir=api_dir)
