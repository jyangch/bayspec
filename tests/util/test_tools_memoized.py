"""Unit tests for memoized method and property caching helpers."""

import numpy as np

import bayspec.util.tools as tools_module
from bayspec.util.tools import (
    _MEMOIZED_CACHE_SIZE,
    clear_memoized,
    clear_memoized_property,
    memoized,
    memoized_property,
)


def test_memoized_normalizes_default_positional_and_keyword_arguments():
    class Calculator:
        def __init__(self):
            self.calls = 0

        @memoized
        def calculate(self, scale='log', pointwise=True):
            self.calls += 1
            return object()

    calculator = Calculator()

    implicit = calculator.calculate()
    positional = calculator.calculate('log', True)
    keyword = calculator.calculate(scale='log', pointwise=True)

    assert positional is implicit
    assert keyword is implicit
    assert calculator.calls == 1


def test_memoized_is_a_plain_decorator_that_accepts_set_arguments():
    class Counter:
        def __init__(self):
            self.calls = 0

        @memoized
        def count(self, items):
            self.calls += 1
            return len(items)

    counter = Counter()

    assert counter.count({1, 'a'}) == 2
    assert counter.count({'a', 1}) == 2
    assert counter.calls == 1


def test_memoized_keeps_default_lru_size_and_clears_all_caches():
    class Square:
        def __init__(self):
            self.calls = 0

        @memoized
        def square(self, x):
            self.calls += 1
            return x * x

    square = Square()
    for x in range(_MEMOIZED_CACHE_SIZE + 1):
        square.square(x)
    assert square.calls == _MEMOIZED_CACHE_SIZE + 1

    square.square(_MEMOIZED_CACHE_SIZE)
    assert square.calls == _MEMOIZED_CACHE_SIZE + 1
    # 0 was evicted as least recently used
    square.square(0)
    assert square.calls == _MEMOIZED_CACHE_SIZE + 2

    array = np.arange(3.0)
    square.square(array)
    # in-place change invalidates the content-hashed entry
    array[0] = 5.0
    np.testing.assert_array_equal(square.square(array), array**2)
    assert square.calls == _MEMOIZED_CACHE_SIZE + 4

    clear_memoized(square)
    square.square(0)
    assert square.calls == _MEMOIZED_CACHE_SIZE + 5


def test_memoized_property_prefix_drives_both_cache_and_clear():
    class Holder:
        @memoized_property()
        def value(self):
            return 1

    holder = Holder()
    assert holder.value == 1
    prefix = tools_module._MEMOIZED_PROPERTY_PREFIX
    assert {f'{prefix}value', f'{prefix}dep_value'} <= set(vars(holder))

    clear_memoized_property(holder)
    assert not any(attr.startswith(prefix) for attr in vars(holder))
