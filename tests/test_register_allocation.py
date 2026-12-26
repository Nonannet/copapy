import random

import pytest

import copapy as cp
from copapy._compiler import _Program
from copapy._target import collect_roots


def load_store_names(ops: list) -> list[str]:
    return [node.name for _, node in ops if node.name.startswith(('load_', 'store_'))]


def test_commutative_swap():
    # After a - b, c is in register 0 and b in register 1: b + c needs no
    # load with swapped operands and c is not stored
    a, b = cp.value(1.5), cp.value(2.0)
    c = a - b
    d = b + c

    p = _Program(collect_roots([d]), {})
    names = load_store_names(p.extended_output_ops)
    assert sum(n.startswith('load_') for n in names) == 2  # a and b
    assert sum(n.startswith('store_') for n in names) == 1  # d

    tg = cp.Target()
    tg.compile(d)
    tg.run()
    assert tg.read_value(d) == pytest.approx(1.5)


def test_random_dag():
    # Values in [-1, 1], each operation uses random earlier values
    rng = random.Random(1)
    values = [(cp.value(x), x) for x in (rng.uniform(-1, 1) for _ in range(6))]
    for _ in range(120):
        (a, xa), (b, xb) = rng.choice(values), rng.choice(values)
        op = rng.randrange(4)
        if op == 0:
            values.append((0.5 * (a + b), 0.5 * (xa + xb)))
        elif op == 1:
            values.append((0.5 * (b - a), 0.5 * (xb - xa)))
        elif op == 2:
            values.append((a * b, xa * xb))
        else:
            values.append((-a, -xa))
    outputs = values[-10:] + rng.sample(values[6:-10], 10)

    tg = cp.Target()
    tg.compile([v for v, _ in outputs])
    tg.run()
    for v, x in outputs:
        assert tg.read_value(v) == pytest.approx(x, abs=1e-5)
