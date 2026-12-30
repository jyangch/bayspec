import subprocess
import sys

import pytest

from _test_support import require_xspec
from bayspec.model import apply_xspec_state, capture_xspec_state, xspec_state_context


def test_infer_layer_reuses_model_layer_xspec_state_helpers():
    from bayspec.infer import analyzer
    from bayspec.infer.samplers import _pool

    assert _pool.capture_xspec_state is capture_xspec_state
    assert _pool.apply_xspec_state is apply_xspec_state
    assert analyzer.capture_xspec_state is capture_xspec_state
    assert analyzer.xspec_state_context is xspec_state_context


def test_xspec_state_module_does_not_import_xspec():
    code = (
        'import sys; import bayspec.model, bayspec.infer.analyzer, bayspec.infer.samplers._pool; '
        "print('bayspec.model.xspec' in sys.modules or 'xspec_models_cxc' in sys.modules)"
    )
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)

    assert out.stdout.strip() == 'False'


def test_xspec_state_helpers_are_noops_without_a_snapshot(monkeypatch):
    monkeypatch.delitem(sys.modules, 'bayspec.model.xspec', raising=False)

    assert capture_xspec_state() is None
    assert apply_xspec_state(None) is None
    with xspec_state_context(None):
        assert 'bayspec.model.xspec' not in sys.modules


@pytest.mark.xspec
def test_xspec_state_is_captured_applied_and_restored():
    xsp_mod = require_xspec()

    original = capture_xspec_state()
    assert original == (xsp_mod.abund(), xsp_mod.xsect(), dict(xsp_mod.cosmo()))
    ab, xs, co = original
    other = (
        'wilm' if ab != 'wilm' else 'angr',
        'vern' if xs != 'vern' else 'bcmc',
        {**co, 'h0': co['h0'] + 1.0},
    )

    try:
        with xspec_state_context(other):
            assert capture_xspec_state() == other
        assert capture_xspec_state() == original

        apply_xspec_state(other)
        assert capture_xspec_state() == other
    finally:
        apply_xspec_state(original)

    assert capture_xspec_state() == original


@pytest.mark.xspec
def test_xspec_state_helpers_live_in_xspec_package_but_stay_out_of_star_import():
    xsp_mod = require_xspec()

    for name in ('capture_state', 'apply_state', 'state_context'):
        assert callable(getattr(xsp_mod, name))
        assert name not in xsp_mod.__all__


@pytest.mark.xspec
def test_chatter_holds_the_xspec_lock(monkeypatch):
    xsp_mod = require_xspec()

    entered = []

    class RecordingLock:
        def __enter__(self):
            entered.append(True)

        def __exit__(self, *exc_info):
            return False

    level = xsp_mod.chatter()
    monkeypatch.setattr(xsp_mod, '_XSPEC_LOCK', RecordingLock())
    xsp_mod.chatter(level)

    assert xsp_mod.chatter() == level
    assert len(entered) == 2
