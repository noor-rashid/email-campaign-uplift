# Email campaign uplift

Did an email campaign really increase website visits, and how sure can we be?

This project analyses an email A/B test end to end, from planning the sample size to deciding whether
to roll the email out. I wrote the statistics by hand in Python, checked them against standard
libraries, and tested them with pytest. The aim is to show the trade-offs and checks behind an
experiment result, not just the final p-value.

## The data

[Kevin Hillstrom's MineThatData email dataset](http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv):
64,000 customers, randomly split into three equal groups: a men's email, a women's email, and no
email. The outcome is `visit` (did the customer visit the website in the two weeks after the email?).
The analysis compares **Womens E-Mail** (treatment) with **No E-Mail** (control).

## Key results

| Question | Method | Result |
|---|---|---|
| Did the random split work? | Chi-square SRM check | p = 0.90, no sample ratio mismatch |
| Did the email increase visits? | One-sided two-proportion z-test | z ≈ 13.95, p < 0.001 |
| By how much? | Absolute and relative lift | +4.52 percentage points (10.62% → 15.14%), +42.6% |
| How precise is that? | Wald and bootstrap 95% CI | Wald 3.89 to 5.16 pp, bootstrap 3.90 to 5.16 pp |
| Is the test well calibrated? | AA test (2,000 random splits of the control group) | 5.35% false alarms at alpha 0.05 |
| What does peeking do? | Simulation, no true effect | False alarms rise from 4.85% (1 look) to 17.95% (10 looks) |
| Can pre-test data reduce the noise? | CUPED with past-year spend | Only 0.40% less variance: spend barely predicts visits (R = 0.063) |

## Write-ups

- [Before you trust your A/B test: SRM, AA tests and peeking](posts/hillstrom-ab-test.md):
  power, SRM, balance checks, z-test, confidence intervals, AA tests, peeking and the decision.
- CUPED and variance reduction (in progress).

## What's in the code

All functions are in [`src/email_campaign_uplift/stats.py`](src/email_campaign_uplift/stats.py):

| Area | Functions |
|---|---|
| Data quality | `srm_check` |
| Hypothesis test | `z_test_two_proportion`, `calculate_lift` |
| Confidence intervals | `wald_ci_diff`, `bootstrap_ci_diff` |
| Power and sample size | `sample_size_two_proportion`, `mde_two_proportion`, `simulate_power` |
| Test validity | `aa_test_p_values`, `false_positive_rate`, `simulate_peeking` |
| Variance reduction | `cuped_theta`, `cuped_adjust` |

[`main.py`](src/email_campaign_uplift/main.py) runs the full analysis on Hillstrom and prints each
result. The tests in [`tests/`](tests/) check the functions against hand-worked examples, statsmodels,
known simulation results and edge cases. For the main functions, I also broke the code on purpose
(mutation checks) to confirm that at least one test fails.

## How to run it

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
uv sync                                          # install dependencies
mkdir data                                       # the data folder is not tracked by git
uv run python -m email_campaign_uplift.data      # download the Hillstrom data to data/
uv run python -m email_campaign_uplift.main      # run the full analysis
uv run pytest                                    # run the tests
uv run ruff check .                              # lint
```

GitHub Actions runs ruff and the tests on every push.

## Roadmap

- [x] Project setup, data loading, SRM check
- [x] Two-proportion z-test by hand, checked against statsmodels; Wald and bootstrap intervals
- [x] Power and minimum detectable effect: derived and simulated
- [x] AA test and peeking simulation
- [x] CUPED variance reduction
- [ ] Subgroups: multiple comparisons, heterogeneous effects (T-learner), Qini curve, targeting rule
- [ ] Final memo and write-ups
