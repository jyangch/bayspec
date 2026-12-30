import numpy as np

from bayspec.model.local import pl
from bayspec.model.user.user import user


def test_user_template_is_a_log_normalised_power_law():
    model = user()
    assert list(model.config) == ['redshift']
    assert list(model.params) == ['lognorm', 'index']
    assert model.type == 'add' and model.expr == 'model'

    model.params['lognorm'].val = 0.5
    model.params['index'].val = -1.5
    E = np.array([1.0, 10.0, 100.0])
    np.testing.assert_allclose(model.func(E), 10**0.5 * E**-1.5, rtol=1e-14)
    assert model.func(10.0) == 10**0.5 * 10.0**-1.5

    model.config['redshift'].val = 1.0
    np.testing.assert_allclose(model.func(E), 10**0.5 * (2 * E) ** -1.5, rtol=1e-14)


def test_user_template_composes_and_integrates():
    model = user()
    assert (model + pl()).type == 'add'
    assert np.isfinite(model.phtflux(10, 100, 100))
