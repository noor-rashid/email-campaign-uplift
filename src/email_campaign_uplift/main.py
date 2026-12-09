import numpy as np

from email_campaign_uplift.data import get_metric_group_sizes, load_hillstrom_data
from email_campaign_uplift.stats import (
    aa_test_p_values,
    bootstrap_ci_diff,
    calculate_lift,
    false_positive_rate,
    mde_two_proportion,
    sample_size_two_proportion,
    simulate_peeking,
    simulate_power,
    srm_check,
    wald_ci_diff,
    z_test_two_proportion,
)

treatment_group = "Womens E-Mail"
control_group = "No E-Mail"
metric_col = 'visit'
group_col = 'segment'
expected_shares = [1/3, 1/3, 1/3]
srm_alpha = 0.001
z_test_alpha = 0.05
power = 0.8
ci_alpha = 0.05
n_boot = 10000
seed = 42
mde_target = 0.01

if __name__ == "__main__":
    data = load_hillstrom_data("data/hillstrom_data.csv")
    obs_counts = data[group_col].value_counts()
    p_value_srm = srm_check(obs_counts, expected_shares)
    print(f"the p_value for the SRM returned by the chisquare goodness of fit test is: {p_value_srm}")
    if p_value_srm < srm_alpha:
        print("SRM likely. You should stop the process and find the root cause")
    group_sizes = get_metric_group_sizes(data, group_col, metric_col)
    print("#"*80)
    print("GROUP SIZES".center(78))
    print("#"*80)
    print(group_sizes)
    print("#"*80)
    success_t = group_sizes.loc[treatment_group, 'sum']
    success_c = group_sizes.loc[control_group, 'sum']
    size_t = group_sizes.loc[treatment_group, 'count']
    size_c = group_sizes.loc[control_group, 'count']
    success_t_rate = group_sizes.loc[treatment_group, 'mean']
    success_c_rate = group_sizes.loc[control_group, 'mean']
    print("Perform a one sided two-proportion z test; a positive z means treatment success rate is higher")
    print("The treatment success rate was", round(success_t_rate, 3)*100,"%")
    print("The control success rate was", round(success_c_rate,3)*100,"%")
    z, p_value = z_test_two_proportion(success_t, success_c, size_t, size_c)
    print(f"z_statistic is POSITIVE: {z>0}")
    print("the z statitic was", round(z, 3))
    print("the p_value from the ztest", p_value)
    if p_value < z_test_alpha: 
        print(f"the p_value from the one side two-proportioned z_test was < {z_test_alpha}")
        print("We can therefore reject the null hyptothesis in favour of the alternative hypothesis that the treatment increases the true visit rate")
    else:
        print("p_value greater than our stated alpha", p_value, z_test_alpha)
        print("therefore, we fail to reject the null hypothesis that there is no difference between treatment and control ")
    print("#"*80)
    print()
    print()
    print("LIFT AND CONFIDENCE INTERVALS".center(78))
    print()
    print()
    print("#"*80)
    print()
    print()
    print()
    print()
    absolute_lift, relative_lift = calculate_lift(success_t, success_c, size_t, size_c)
    wald_lower, wald_upper = wald_ci_diff(success_t, success_c, size_t, size_c, ci_alpha)
    b_lower, b_upper = bootstrap_ci_diff(success_t, success_c, size_t, size_c, n_boot, ci_alpha, seed)
    print(f"Absolute lift: {absolute_lift*100:.2f} pct points")
    print(f"Relative lift: {relative_lift:.1%}")
    print(f"{1-ci_alpha:.0%} Wald CI: {wald_lower*100:.2f} to {wald_upper*100:.2f} pct points")
    print(f"{1-ci_alpha:.0%}  Bootstrap CI: {b_lower*100:.2f} to {b_upper*100:.2f} pct points")
    if wald_lower > 0:
        print("Both ends are above 0: treatment raised the visit rate.")
    elif wald_upper < 0: 
        print("Both ends are below 0: treatment lowered the visit rate")
    else: 
        print("The interval includes 0: no clear effect")
    print("#"*80)
    print("#"*80)
    print()
    print()
    print("SAMPLE SIZE & POWER".center(78))
    print()
    print()
    print("#"*80)
    print()
    print()
    print()
    p_c = success_c_rate
    n_per_group = min(size_t, size_c)
    mde = mde_two_proportion(p_c, n_per_group, z_test_alpha, power)
    p_t = p_c + mde_target
    sample_size = sample_size_two_proportion(p_c, mde_target, z_test_alpha, power)
    power_result = simulate_power(p_c, p_t, sample_size, z_test_alpha)
    print(f"The smallest absolute lift we can detect: {mde*100:.2f} pct points")
    print(f"The sample size required to detect 1 pct point of lift: {sample_size}")
    print(f"The probability of detecting an effect as large as {mde_target*100:.2f} pct points is {power_result:.0%}")
    print(f"The observed lift of {absolute_lift*100:.2f} pct points is {(absolute_lift)/(mde):.1f} times the MDE of {mde*100:.2f} pct points: the test was big enough to detect it")
    print("\n"*3)
    print("#"*80)
    print("\n"*3)
    print("AA TEST and PEEKING".center(78))
    print("\n"*3)
    print("#"*80)
    control_segment = data.loc[data[group_col]==control_group]
    visits = control_segment[metric_col]
    visit_array = np.array(visits)
    aa_p_values = aa_test_p_values(visit_array, seed=seed)
    false_alarm_rate = false_positive_rate(aa_p_values, z_test_alpha)
    print(f"The false alarm rate at alpha = 0.05: {false_alarm_rate}")
    print(f"The false alarm rate at alpha = 0.5: {false_positive_rate(aa_p_values, 0.5)}")
    n_looks = range(1,20,5)
    for n_looks in [1,5,10,20]:
        rate = simulate_peeking(p_c, n_per_group, n_looks)
        print(f"n_looks={n_looks:2d} false_alarm_rate={rate:.4f}")
