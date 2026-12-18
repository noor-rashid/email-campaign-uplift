import math

import numpy as np
from scipy.stats import chisquare, norm


def srm_check(obs_counts: list[int], expected_shares: list[float]) -> float:
    """performing a chisquare goodness of fit test to check SRM"""
    total_users = sum(obs_counts)
    expected = [i*total_users for i in expected_shares]
    chi = chisquare(f_obs=obs_counts, f_exp=expected)
    return chi[1]

def z_test_two_proportion(success_t: int, success_c: int, size_t: int, size_c: int) -> tuple[float, float]:
    """one sided two-proportion z_test: tests whether treatment success rate is higher than 
    the control success rate.

    uses a pooled standard error undr the null hypothesis (p_t == p_c). The z_statistic
    is (p_t - p_c)/se, so a positive z means that treatment is higher
    
    Args: 
        success_t: #number of successes in treatment group
        success_c:  #number of successes in control group
        size_t:  #size of the treatment group
        size_c: #size of the control group

    Returns:
        (z, p_value) as floats. p_value is the upper tail area
        
    """
    #point estimates for the success rate for each group
    p_t = success_t/size_t  
    p_c = success_c/size_c 

    #pooled proportion. best estimate of the shared rate under H0
    p_pooled = (success_t+success_c)/(size_t+size_c) 

    #pooled standard error of the differene: sqrt(p*(1-p)*(1/size_t + 1/size_c))
    pooled_variance = p_pooled*(1-p_pooled) 
    se = np.sqrt(pooled_variance * (1/size_t+1/size_c))
    
    #test stat, observed difference divided by the standard error under h0
    z = (p_t - p_c) / se
    
    #one sided pval, probability of a z at least this large under h0
    p_value = norm.sf(z) 
    
    return (z, p_value) 



def calculate_lift(success_t: int, success_c: int, size_t: int, size_c: int) -> tuple[float, float]:
    """
    calculates the absolute and relative lift between the two variants.

    Args:
        success_t: int, number of successes in treatment
        success_c: int, number of successes in control
        size_t: int, total size of treatment
        size_c: int, total size of control

    Returns:
        absolute_lift: float, fraction, difference between treatment and control
        relative_lift: float, fraction, change between treatment and control

    """

    p_t = success_t / size_t 
    p_c = success_c / size_c

    abs_lift = p_t - p_c
    rel_lift = (p_t-p_c)/p_c

    return abs_lift, rel_lift

def wald_ci_diff(success_t: int, success_c: int, size_t: int, size_c: int, alpha: float = 0.05) -> tuple[float, float]:
    """
    creates 1-alpha confidence interval. unpooled. two-sided
    
    Args:
        success_t: int, number of successes in treatment
        success_c: int, number of successes in control
        size_t: int, total size of treatment
        size_c: int, total size of control
        alpha: float, significance level

    Returns:
        lower: float
        upper: float
    """
    #point estimates
    p_t = success_t / size_t
    p_c = success_c / size_c
    diff = p_t - p_c

    #standard error
    variance_t = p_t*(1-p_t)
    variance_c = p_c*(1-p_c)
    se = np.sqrt(variance_t/size_t + variance_c/size_c)

    #confidence intervals at 95%
    alpha = alpha/2
    critical_val = norm.ppf(1-alpha)

    upper = diff + critical_val * se
    lower = diff - critical_val * se
    

    return lower, upper

def bootstrap_ci_diff(success_t: int, success_c: int, size_t: int, size_c: int, n_boot: int =10_000, alpha: float =0.05, seed: int = 42) -> tuple[float, float]:
    """
    performs confidence interval bootstrap sampling

    Args:
        success_t: int, number of successes in treatment
        success_c: int, number of successes in control
        size_t: int, total size of treatment
        size_c: int, total size of control
        n_boot: int, number of bootstrap samples
        alpha: float, significance level
        seed: int, for reproducibility 
    
    Returns:
        a two-sided (1 - alpha) confidence interval for the difference in rates (treatment − control), using the percentile bootstrap
        lower: float, lower bound of confidence interval
        upper: float, upper bound of confidence interval

    """

    rng = np.random.default_rng(seed)
    treatment_ones = np.ones(success_t)
    treatment_zeros = np.zeros(size_t-success_t)
    treatment_total = np.concatenate([treatment_ones, treatment_zeros])

    control_ones = np.ones(success_c)
    control_zeros = np.zeros(size_c-success_c)
    control_total = np.concatenate([control_ones, control_zeros])

    lifts = np.empty(n_boot)

    for i in range(n_boot):
        treatment_sample = rng.choice(treatment_total, size=size_t, replace=True)
        control_sample = rng.choice(control_total, size=size_c, replace=True)
        diff_of_means = treatment_sample.mean() - control_sample.mean()
        lifts[i] = diff_of_means
    
    lower, upper = np.quantile(lifts, [alpha/2, 1-alpha/2])
    return lower, upper

def sample_size_two_proportion(p_c: float, mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """per group. one sided. pooled under H0 / owned rates under H1, rounded up
    
    Args:
        p_c: float, rate of success in control
        mde: float, minimum detectable , absolute lift, percentage points
        alpha: float, significance level
        power: float, probability of detecting an effect if it is real and practical

    Returns:
        n: int, rounded up. required sample size for this power and alpha
    
    """
    p_t = p_c + mde
    p = (p_t+p_c)/2
    z_alpha = norm.ppf(1-alpha)
    z_power = norm.ppf(power)
    alpha_part = z_alpha*np.sqrt(2*p*(1-p))
    power_part = z_power * np.sqrt(p_c*(1-p_c)+p_t*(1-p_t))
    n = (alpha_part+power_part)**2/mde**2
    return math.ceil(n)

def mde_two_proportion(p_c: float, n_per_group: int, alpha: float=0.05, power: float=0.8, step=0.0001):

    """
    finds the smallest absolute lift a one-sided two-proportion z-test can detect
    with n_per_group people in each group.

    Starts at mde = step and adds step until sample_size_two_proportion says
    the people needed fit in n_per_group. Used instead of algebra, because
    mde appears inside both square roots of the sample size formula.

    Args:
        p_c: float, control success rate, e.g. 0.106
        n_per_group: int, people available in each group
        alpha: float, one-sided significance level
        power: float, chance of rejecting H0 when the lift really is mde
        step: float, how much mde grows each round (0.0001 = 0.01 pct points)

    Returns:
        mde: float, smallest detectable absolute lift, accurate to about one step
    """
    mde = step
    while sample_size_two_proportion(p_c, mde, alpha, power) > n_per_group:
        mde += step  
    return mde

def simulate_power(p_c: float, p_t: float, n_per_group: int, alpha: float = 0.05, n_sims: int = 2000, seed: int = 42) -> float:
    """
    estimates power by simulating many pretend experiments

    Each round draws a random success count for each group from its true rate,
    runs z_test_two_proportion on the counts, and counts a win if p < alpha.

    Args:
        p_c: float, true success rate in control
        p_t: float, true success rate in treatment
        n_per_group: int, number of people in each group
        alpha: float, significance level (one-sided)
        n_sims: int, number of simulated experiments
        seed: int, for reproducibility

    Returns:
        power: float, share of simulated experiments where the test found the effect
        (when p_t equals p_c this is the false positive rate, close to alpha)
    """


    rng = np.random.default_rng(seed)
    
    wins = 0
    
    
    for i in range(n_sims):
        success_t = rng.binomial(n_per_group, p_t)
        success_c = rng.binomial(n_per_group, p_c)
        _, p = z_test_two_proportion(success_t, success_c, n_per_group, n_per_group)
        if p < alpha:
            wins += 1
    power = wins/n_sims
    return power

def false_positive_rate(p_values: np.ndarray, alpha: float = 0.05)-> float:
    """when there is no effect, this will show the false alarm rate
    
    Args:
        p_values: np.ndarray, p_values
        alpha: float, chosen significance level
    
    Returns:
        the false positive rate
    
    """
    fr = sum(p_values <  alpha)
    return fr / len(p_values)

def aa_test_p_values(outcomes: np.ndarray, n_sims: int =2000, seed: int =42) -> np.ndarray:

    """shuffles one group into two random halves n_sims times and runs the z-test on each split

    Args:
        outcomes: an array of outcomes
        n_sims: the number of times to run the simulation
        seed: for reproducibility
    
    Returns
        an array of n_sims p_values

    """
    
    rng = np.random.default_rng(seed)

    p_values = np.empty(n_sims)
    half = len(outcomes)//2
    
    for i in range(n_sims):
        #shuffle
        shuffle = rng.permutation(outcomes)
        treatment_half = shuffle[:half]
        control_half = shuffle[half:] 
        success_t = np.sum(treatment_half)
        success_c = np.sum(control_half)
        size_t = len(treatment_half)
        size_c = len(control_half)
        _, p = z_test_two_proportion(success_t, success_c, size_t, size_c)
        p_values[i] = p
    
    return p_values

def simulate_peeking(p: float, n_per_group: int, n_looks: int, alpha: float = 0.05, n_sims: int = 2000, seed: int = 42) -> float:

    """

    simulate two-proportion experiment peeking and estimate the false alarm rate

    Args:
        p: float, true rate in both groups
        n_per_group: int, people per group at the end
        n_looks: int, how many checks
        alpha: float, significance level 
        n_sims: int, number of times to repeat the sim
        seed: int, for reproducibility
    
    Returns:
        float: estimated alarm rate. with no effect, this should be close to alpha
    """
    rng = np.random.default_rng(seed)
    wins = 0

    for _ in range(n_sims):
        outcomes_t = rng.binomial(1, p, n_per_group)
        outcomes_c = rng.binomial(1, p, n_per_group)
        for k in range(1, n_looks+1):
            n_seen = n_per_group * k // n_looks
            success_t = outcomes_t[:n_seen].sum()
            success_c = outcomes_c[:n_seen].sum()
            _, p_value = z_test_two_proportion(success_t, success_c, n_seen, n_seen)
            if p_value < alpha:
                wins += 1
                break
    return wins/n_sims
    
def cuped_theta(x: np.ndarray, y:np.ndarray) -> float:
    """
    works out how of the outcome the pre-experiment covariate predicts

    Args:
        x: np.array, covariate, measured pre-experiment period. 
        y: str, target metric
    
    Returns:
        theta: float, identical to the slope in ols regression

    """

    #calculate theta from covariate and target metric

    r = np.corrcoef(x, y)[0,1]
    theta = r * (y.std() / x.std())

    return theta 

def cuped_adjust(x: np.ndarray, y:np.ndarray, theta: float) -> np.ndarray:
    """
    removes the variance that can be explained by the ols regression line. 
    ajdusted array returned has centred mean

    Args:
        x: np.array, covariate measured in pre-experiment period
        y: np.array, target metric
        theta: float, identical to the slope in ols regression

    Returns:
        adjusted_metric: np.array of same length as y. With centred mean and reduced variance

    """

    adjusted_metric = y - theta * (x - x.mean())

    return adjusted_metric
