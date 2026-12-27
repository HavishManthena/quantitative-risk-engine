import unittest
import numpy as np
import numpy as np
from risk import *

def test_fractional_tail():
    result = historical_tail([1, 2, 3, 4], 0.625)
    assert result['var'] == 3
    np.testing.assert_allclose(result['es'], (4 + 0.5 * 3) / 1.5, rtol=1e-06, atol=1e-12)

def test_tail_order():
    for conf in [0.5, 0.95, 0.999]:
        r = historical_tail([1, 3, 5, 7, 9], conf)
        assert r['es'] >= r['var'] - 1e-12

def test_gaussian_constant():
    assert gaussian_tail([4, 4, 4]) == {'var': 4.0, 'es': 4.0}

def test_cov_recursion():
    c = ewma_cov([[1, 0], [0, 2]], 0.5)
    assert np.allclose(c, [[0.5, 0], [0, 2]])
    assert np.linalg.eigvalsh(c).min() >= 0

def test_pnl_and_drawdown():
    assert np.allclose(portfolio_losses([[0.1, -0.1]], [0.75, 0.25]), [-0.05])
    np.testing.assert_allclose(drawdown([-0.1, 0.2, -0.25]), -0.25, rtol=1e-06, atol=1e-12)
    np.testing.assert_allclose(stress([0.5, 0.5], [[-0.2, -0.4]])[0], -0.3, rtol=1e-06, atol=1e-12)

def test_bootstrap_reproducible():
    a = block_bootstrap_es(np.arange(40), samples=30)
    assert a == block_bootstrap_es(np.arange(40), samples=30)
    assert a['upper'] >= a['lower']

def test_reject_inputs():
    with unittest.TestCase().assertRaises(ValueError):
        historical_tail([np.nan])
    with unittest.TestCase().assertRaises(ValueError):
        historical_tail([1], 1)

def test_exception_counts():
    assert exception_test([1, 2, 3], [2, 2, 2], 0.9)['exceptions'] == 1

def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f))
