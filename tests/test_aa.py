import numpy as np

import pytest

from email_campaign_uplift.stats import false_positive_rate

def test_false_positive_rate_small_list():
    p_values = np.array([0.01, 0.20, 0.04, 0.90, 0.60])
    assert false_positive_rate(p_values) == pytest.approx(0.4)