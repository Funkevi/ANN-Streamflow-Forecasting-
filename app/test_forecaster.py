"""Run with:  python -m pytest app"""
from datetime import date

import numpy as np
import pytest

from forecaster import NOTEBOOK_RMSE, WINDOW, Forecaster


@pytest.fixture(scope="module")
def model():
    return Forecaster()


def test_reproduces_the_notebook_scores(model):
    scores = model.scores()
    for name, expected in NOTEBOOK_RMSE.items():
        for group, value in expected.items():
            assert scores[name][group] == pytest.approx(value, abs=0.01)
    assert model.selftest()[0]


def test_test_period_and_peak_split(model):
    assert (model.day(0), model.day(700)) == (date(2008, 1, 31), date(2009, 12, 31))
    assert model.peak_level == pytest.approx(4110.0)
    assert int((model.actual >= model.peak_level).sum()) == 71


def test_forecast_never_sees_the_day_it_predicts(model):
    """Changing the target day's flow and everything after it must not change its forecast."""
    k = 300
    t = model.targets[k]
    edited = model._scaled.copy()
    edited[t:] = 9.9
    window = edited[None, t - WINDOW:t]
    assert model._lstm(window)[0] == pytest.approx(model.predicted["LSTM"][k])
    assert model._ann(window)[0] == pytest.approx(model.predicted["ANN"][k])


def test_dates_outside_the_test_years_are_refused(model):
    assert model.index_of(date(2008, 1, 31)) == 0
    for bad in (date(2008, 1, 30), date(2010, 1, 1)):
        with pytest.raises(ValueError):
            model.index_of(bad)


def test_record_is_complete(model):
    assert len(model.flow) == 3653
    assert np.isfinite(model.flow).all() and np.isfinite(model.rain).all()
