import pytest
 
import numpy as np

import pandas as pd

from email_campaign_uplift.stats import cuped_theta, cuped_adjust

rng = np.random.default_rng(seed=42)
x = rng.normal(loc=100, scale=10, size=10000)
noise = rng.normal(loc=0, scale=0.5, size=10000)
y = 0.05*x+noise
y_ind_gen = rng.normal(loc=0, scale=0.5, size=10000)
synthetic_df = pd.DataFrame({"x": x, "y": y, "y_ind":y_ind_gen})

def test_theta_matches_regression_slope():
    assert cuped_theta(x, y) == pytest.approx(np.polyfit(x,y,1)[0], rel=1e-9)

def test_variance_halved_when_correlated():
    theta = cuped_theta(x, y)
    adjusted_y = cuped_adjust(x, y, theta)
    result = adjusted_y.var(ddof=1) / y.var(ddof=1)
    assert result == pytest.approx(0.5045, abs=0.001)

def test_no_reduction_when_independent():
    theta = cuped_theta(x, y_ind_gen)
    adjusted_y_ind = cuped_adjust(x, y_ind_gen, theta)
    result = adjusted_y_ind.var(ddof=1) / adjusted_y_ind.var(ddof=1)
    assert 0.999 <= result <= 1.0

def test_adjusted_mean_unchanged():
    theta = cuped_theta(x, y)
    adjusted_y = cuped_adjust(x, y, theta)
    assert adjusted_y.mean() == pytest.approx(y.mean(), rel=1e-9)