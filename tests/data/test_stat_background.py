"""Statistic and background consistency checks on Data and DataUnit."""

import os
import warnings

import pytest

from bayspec import Data, DataUnit

ME = os.path.join(os.path.dirname(__file__), '..', '..', 'examples', 'data', 'quickstart', 'me')


def make_unit(stat, with_bkg=False):

    bkg = ME + '.bkg' if with_bkg else None

    return DataUnit(src=ME + '.src', bkg=bkg, rsp=ME + '.rsp', notc=[8, 900], stat=stat)


@pytest.mark.parametrize('stat', ['cstat', 'ppstat'])
def test_data_rejects_background_stat_without_background(stat):
    with pytest.raises(ValueError, match='no background'):
        Data([('me', make_unit(stat))])


def test_data_setitem_rejects_background_stat_without_background():
    data = Data([('me', make_unit('pgstat'))])
    with pytest.raises(ValueError, match='no background'):
        data['he'] = make_unit('cstat')
    assert list(data.data) == ['me']


def test_unit_can_be_built_in_any_order_before_joining_data():
    unit = make_unit('cstat')
    unit.bkg = ME + '.bkg'
    data = Data([('me', unit)])
    assert data.stats == ['cstat']


def test_unit_in_data_refuses_switch_to_cstat_without_background():
    unit = make_unit('pstat')
    data = Data([('me', unit)])
    with pytest.raises(ValueError, match='no background'):
        unit.stat = 'cstat'
    assert unit.stat == 'pstat'
    assert data.stats == ['pstat']


def test_unit_in_data_refuses_dropping_background_under_cstat():
    unit = make_unit('cstat', with_bkg=True)
    data = Data([('me', unit)])
    with pytest.raises(ValueError, match='no background'):
        unit.bkg = None
    assert unit.bkg is not None
    assert data.stats == ['cstat']


def test_pstat_with_background_warns():
    with pytest.warns(UserWarning, match='ignores the background'):
        Data([('me', make_unit('pstat', with_bkg=True))])


def test_matching_stats_pass_silently():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', UserWarning)
        data = Data([('a', make_unit('pstat')), ('b', make_unit('cstat', with_bkg=True))])

    assert [w for w in caught if issubclass(w.category, UserWarning)] == []
    assert data.stats == ['pstat', 'cstat']
