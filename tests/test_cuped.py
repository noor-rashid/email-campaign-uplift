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
    assert cuped_theta(x, y) == pytest.approx(np.polyfit(x,y,1), rel=1e-9)

