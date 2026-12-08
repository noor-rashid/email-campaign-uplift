
from email_campaign_uplift.stats import simulate_peeking

n_per_group = 10000
p = 0.10

def test_peeking_one_look_near_alpha():
    result = simulate_peeking(p, n_per_group, n_looks=1)

    assert 0.03 <= result <= 0.07

def test_peeking_ten_looks_inflated():
    n_looks = 10
    assert simulate_peeking(p, n_per_group, n_looks) > 0.12

def test_peeking_more_looks_more_alarms():
    five = simulate_peeking(p, n_per_group, n_looks=5)
    twenty = simulate_peeking(p, n_per_group, n_looks=20)

    assert twenty > five

def test_peeking_same_seed_same_result():
    assert simulate_peeking(p, n_per_group, n_looks=10, seed=1) == simulate_peeking(p, n_per_group, n_looks=10, seed=1)

def test_peeking_ten_looks_not_too_high():
    assert simulate_peeking(p, n_per_group, n_looks=10) < 0.25