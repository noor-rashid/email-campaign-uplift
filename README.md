# Email campaign uplift

Did an email campaign increase the number of website visits? How sure can we be of the result?

This project analyses an email A/B test from start to end. The analysis starts with the sample
size plan. It stops with the decision to send, or not to send, the email to all customers.

I wrote the statistical functions in Python. I compared the results with standard libraries, and I
tested the functions with pytest. The purpose of this project is to show the checks and the
trade-offs behind an experiment result. The final p-value is only one part of this result.

## The data

[Kevin Hillstrom's MineThatData email dataset](http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv)
contains 64,000 customers. The customers are in three equal groups, and the groups are random:

- Group 1 got an email about men's products.
- Group 2 got an email about women's products.
- Group 3 got no email.

The outcome is `visit`. This value shows if a customer visited the website in the two weeks after
the email. The analysis compares two groups:

- Treatment: **Womens E-Mail**
- Control: **No E-Mail**

## Key results

| Question | Method | Result |
|---|---|---|
| Is the random split correct? | Chi-square sample ratio mismatch (SRM) check | p = 0.90. There is no SRM. |
| Did the email increase visits? | One-sided two-proportion z-test | z ≈ 13.95, p < 0.001 |
| What is the size of the increase? | Absolute lift and relative lift | +4.52 percentage points (10.62% to 15.14%), +42.6% |
| How precise is the result? | Wald and bootstrap 95% confidence intervals | Wald: 3.89 to 5.16 pp. Bootstrap: 3.90 to 5.16 pp. |
| Is the test correct when there is no effect? | AA test (2,000 random splits of the control group) | 5.35% false alarms with alpha = 0.05 |
| What occurs if we look at the results too early? | Peeking simulation with no true effect | False alarms increase from 4.85% (1 look) to 17.95% (10 looks). |
| Can data from before the test decrease the noise? | CUPED with past-year spend | The variance decreases by only 0.40%. Past spend does not predict visits well (R = 0.063). |

## Write-ups

- [Before you trust your A/B test: SRM, AA tests and peeking](posts/hillstrom-ab-test.md).
  This post explains power, SRM, balance checks, the z-test, confidence intervals, AA tests,
  peeking and the decision.
- [CUPED barely helps reduce variance in Hillstrom data, why?](posts/cuped.md).
  This post explains how CUPED works, why it gives only a small gain on the Hillstrom data, and
  when it is worth using.

## The code

All the functions are in [`src/email_campaign_uplift/stats.py`](src/email_campaign_uplift/stats.py):

| Area | Functions |
|---|---|
| Data quality | `srm_check` |
| Hypothesis test | `z_test_two_proportion`, `calculate_lift` |
| Confidence intervals | `wald_ci_diff`, `bootstrap_ci_diff` |
| Power and sample size | `sample_size_two_proportion`, `mde_two_proportion`, `simulate_power` |
| Test validity | `aa_test_p_values`, `false_positive_rate`, `simulate_peeking` |
| Variance reduction | `cuped_theta`, `cuped_adjust` |

[`main.py`](src/email_campaign_uplift/main.py) does the full analysis on the Hillstrom data. It shows
each result on the screen.

The tests are in [`tests/`](tests/). The tests compare the functions with:

- Examples that I calculated by hand
- Results from statsmodels
- Known simulation results
- Edge cases

For the main functions, I also added errors to the code on purpose (mutation checks). Each error
caused one or more tests to fail. This shows that the tests can find these errors.

## How to run the project

You must have [uv](https://docs.astral.sh/uv/) and Python 3.12 or later.

```bash
uv sync                                          # Install the dependencies.
mkdir data                                       # Make the data folder. Git does not track this folder.
uv run python -m email_campaign_uplift.data      # Download the Hillstrom data to data/.
uv run python -m email_campaign_uplift.main      # Do the full analysis.
uv run pytest                                    # Run the tests.
uv run ruff check .                              # Do a lint check.
```

GitHub Actions runs ruff and the tests after each push.

## Roadmap

- [x] Project setup, data load and SRM check
- [x] Two-proportion z-test by hand, compared with statsmodels. Wald and bootstrap intervals.
- [x] Power and minimum detectable effect: calculated and simulated
- [x] AA test and peeking simulation
- [x] CUPED variance reduction
- [ ] Subgroups: multiple comparisons, different effects for each group (T-learner), Qini curve, targeting rule
- [ ] Final memo and write-ups
