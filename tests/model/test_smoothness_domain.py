"""Nonpositive smoothness must be rejected before spectral evaluation."""

import warnings

import numpy as np
import pytest

from bayspec.model.local.additive import csbpl, dsbpl, sbpl, tsbpl


@pytest.mark.parametrize(
    ('model_class', 'key', 'peak'),
    [
        (sbpl, 'smoothness', True),
        (sbpl, 'smoothness', False),
        (csbpl, 'smoothness', True),
        (csbpl, 'smoothness', False),
        (dsbpl, 'smoothness1', True),
        (dsbpl, 'smoothness1', False),
        (dsbpl, 'smoothness2', True),
        (dsbpl, 'smoothness2', False),
        (tsbpl, 'smoothness1', None),
        (tsbpl, 'smoothness2', None),
        (tsbpl, 'smoothness3', None),
    ],
)
@pytest.mark.parametrize('delta', [0.0, -0.3])
def test_nonpositive_smoothness_returns_nan_without_warnings(model_class, key, peak, delta):
    model = model_class()
    if peak is not None:
        model.config['vfv_peak'].val = peak
    model.config[key].val = delta
    methods = [model.func, model.slope_func]
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        for method in methods:
            assert np.isnan(method(100))
            result = method(np.array([[1, 10], [100, 1000]]))
            assert result.shape == (2, 2)
            assert np.issubdtype(result.dtype, np.floating)
            assert np.isnan(result).all()
