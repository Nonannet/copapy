import copapy as cp
import pytest


def test_const_divisor_becomes_mul():
    x = cp.value(7.0)
    i = cp.value(7)
    assert (x / 3.0).net.source.name == 'mul_float_float'
    assert (i / 3).net.source.name == 'mul_float_float'
    assert (x / cp.value(3.0)).net.source.name == 'div_float_float'  # Input, not a constant
    assert (x / 0.0).net.source.name == 'div_float_float'
    assert (x / 2.0 ** 127).net.source.name == 'div_float_float'
    assert (3.0 / x).net.source.name == 'div_float_float'


def test_const_divisor_results():
    x = cp.value(7.0)
    i = cp.value(7)
    outs = [x / 3.0, i / 3, x / 0.0, cp.vector([x, x * 2.0]) / 4, (cp.vector([1.0, 2.0, 5.0]) + x) / 5]
    tg = cp.Target()
    tg.compile(*outs)
    tg.run()
    assert tg.read_value(outs[0]) == pytest.approx(7 / 3, rel=1e-6)
    assert tg.read_value(outs[1]) == pytest.approx(7 / 3, rel=1e-6)
    assert tg.read_value(outs[2]) == float('inf')
    assert list(tg.read_value(outs[3])) == pytest.approx([1.75, 3.5], rel=1e-6)
    assert list(tg.read_value(outs[4])) == pytest.approx([1.6, 1.8, 2.4], rel=1e-6)
