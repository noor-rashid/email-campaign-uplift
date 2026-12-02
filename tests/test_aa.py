import numpy as np
import pytest

from email_campaign_uplift.stats import aa_test_p_values, false_positive_rate

ones = np.ones(2000)
zeros = np.zeros(18000)
outcomes = np.concatenate([ones, zeros])

def test_false_positive_rate_small_list():
    p_values = np.array([0.01, 0.20, 0.04, 0.90, 0.60])
    assert false_positive_rate(p_values) == pytest.approx(0.4)

def test_aa_false_positive_rate_near_alpha():
    p_values = aa_test_p_values(outcomes)
    result = false_positive_rate(p_values) 
    assert 0.04 <= result <= 0.06

def test_aa_half_below_half():
    p_values = aa_test_p_values(outcomes)
    result = false_positive_rate(p_values, alpha=0.5)
    assert 0.47 <= result <= 0.53

def test_aa_same_seed_same_array():
    first = aa_test_p_values(outcomes, seed=42)
    second = aa_test_p_values(outcomes, seed=42)
    assert np.array_equal(first, second)