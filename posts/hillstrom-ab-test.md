# Before you trust your A/B test: SRM, AA tests and peeking.

## Background

The Hillstrom dataset is data provided by MineThatData, and can be
downloaded from TensorFlow. It contains 64000 customers who last
purchased within 12 months and who were involved in an email test.

A third of the customers were randomly assigned to receive an email
campaign featuring Men’s products, a third received emails featuring
women’s products, and a third received no email at all. Their purchasing
behaviour is given in the “history” field, which is the sum they spent
in the preceding 12 months, and the target metric as “visit” which is a
binary 0/1 indicating a visit to the website in the two weeks following
the delivery of the email.

The experiment was done over a two week period and results tracked.

In this case, the team wants to know if the experiment was a success?
Did receiving the email increase visits to the website? To evaluate the
effectiveness of the experiment, we conduct a hypothesis test in the
form of a controlled experiment.

Visits to the website were not tracked before the experiment, leaving
“history” as the covariate of interest.

```python
import math

import numpy as np
import pandas as pd
import scipy.stats
from scipy.stats import norm

url = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
data = pd.read_csv(url)

control = data.loc[data["segment"] == "No E-Mail"]
treatment = data.loc[data["segment"] == "Womens E-Mail"]

groups = data.groupby("segment")["visit"].agg(["sum", "mean", "count"])
success_t = groups.loc["Womens E-Mail", "sum"]
size_t = groups.loc["Womens E-Mail", "count"]
success_c = groups.loc["No E-Mail", "sum"]
size_c = groups.loc["No E-Mail", "count"]

alpha = 0.05
mde = 0.02

data.sample(10)
```

<img src="media/image1.png"
style="width:6.26806in;height:1.89097in" />

## Hypothesis Test 

A controlled experiment using a hypothesis test allows us to isolate
true effects from noise, specifically by measuring the differences
between the two groups. Hypothesis tests allow us to determine if those
differences are significant or if they are just noise.

To do this, we divide the users into two groups:

Control: these customers do not receive the email

Treatment: users who receive the email

With this in mind, we can put forward our hypotheses that we can then
test. First decision is to decide if this should be a one sided or a
two-sided test. One sided means we would only be interested in either an
increase in the true visit rate after receiving the email or a decrease
but not both. Two-sided means we would be interested in both. Here is a
one sided version

Null hypothesis or H0: the email campaign for Women’s products do not
increase the true visit rate in the two weeks following the receipt of
the email.

Alternative Hypothesis: the email campaign increases the true visit rate
in the two weeks following the receipt of the email.

We choose a one-sided test because we only care whether the email
increases visits, not whether it decreases them. We must set this
direction before looking at the data, so we do not change the test after
seeing the result.

Before we measure the differences between the two groups, we should be
careful about a few potential pitfalls. At the start of our experiment,
in the design phase, we set an alpha or significance level.

Sometimes called the false alarm rate, this is the probability of
concluding there is a difference when there is none. If you are anything
like me, the different types of decision errors can sometimes be quite
confusing. Imagine if the true visit rate between the two experiments
was truly equal, and you “replayed” the experiment thousands of times
(this is called an AA-test or a simulation). In this case, for each run,
sometimes control group would come out with a slightly higher rate, and
in others treatment. In this case, our p_values will range very evenly
from 0 to 1. That means if your significance or alpha is set to 0.05,
then 5% of the time you’ll detect an effect even if there was none.

Let’s have a think through some of the most common decision errors:

**Type 1 error (false positive):** In this case, we would conclude that
the email significantly increased the true visit rate when it did not. A
really intuitive example is to think about the boy who cried wolf. The
first two times he tells the villagers there is a wolf (when there was
not) would be an example of a false positive.

**Type 2 error (beta, false negative):** We conclude the email did not
increase the true visit rate when it did. In the boy who cried wolf,
this is the third occasion (there was a wolf, but the villagers did not
believe there was).

**Significance level:** This is chance you’re willing to take that your
experiment incorrectly concluding there was an effect when there was
none. Usually set to 0.05, but can be adjusted upward if you want to
decrease false negatives or decreased to have fewer false positives.

**Power (1 – beta):** If there is an effect, and it is real and
practical, power is the probability of detecting it. It is usually set
to 80% meaning there is an 80% chance of detecting a real effect.

## Power and sample size analysis.

Running a controlled experiment like this means you usually have to
balance a few things. First, as discussed above, is the need to reliably
detect an effect is there is one, and to reduce the chance of detecting
one when there actually isn’t one.

Another key consideration is to get your results quickly. Waiting
forever or long time to receive or compute results can be costly, as is
enrolling a lot of people. To meet these goals, we can perform power
analysis.

Thus, for us to reliably detect an effect, there must be enough people
in the controlled experiment, we must know the effect size we would be
interested in detecting, and we should have a significance. It is also
important to know the baseline rate, i.e what is the effect without the
email. The control group’s visit rate can be used here.

*Figure 1.1*

<img src="media/image2.png"
style="width:6.26806in;height:4.05417in" />

Again if you are like me, it is very hard to conceptualise power
analysis and what it is really for. I like to use visuals in these
cases. Check out Figure 1.1

The dashed line here is the decision boundary. This is also known as the
critical value (for a one sided test like ours, you can find the
critical value using the norm package. norm.ppf(1-alpha) gives the
correct critical value here). To the right of this line means that
results here are “significant”, and to left as “not significant”. The
red curve represents reality when the effect exists. The purple bit, or
beta (or discussed, false negative, type 2 error) is missing a real
effect. In the above figure, the red curve (Ha) is true, but the value
falls to the left of the line so we (incorrectly) conclude the result
there is “not significant”. The area to the right of the line in green
is power, where we can correctly detect the real effect.

So what about sample size? How does it figure in our analysis. To
understand why, we need to look at how the standard error is calculated.
Before we go on though, there are a few terms which can seem pretty
confusing at first.

Variance: this number tells us how spread out the data is from the mean.
We find the difference to the mean, and square it.

Standard deviation: the square root of the variance, and tells us the
average distance of the data from its mean, and is more interpretable
since it is in the same units of measurement.

Standard error: tells us how much a sample average is likely to bounce
around if you take repeated samples from the same group. A smaller
standard error means your sample estimate is probably very close to the
true value

On the last point, we calculate the standard error by dividing the
standard deviation by the square root of the sample size. So, a larger
sample size means a smaller standard error. In Figure 1.1, a smaller
standard errors meanings smaller overlap between the sampling
distributions of Ho and Ha, and thus easier to detect meaningful
differences between them. This leads to higher power.

Lets quickly demonstrate how a larger sample size is required to detect
smaller effects. Suppose we are interested in detecting an effect size
of 2 percentage points. We call this the Minimum Detectable Effect.

Let’s code this up with a function

```python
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
```

We can find our baseline rate from looking at the mean of the control
group in terms of visits:

```python
means = data.groupby("segment")["visit"].agg("mean")
p_c = means["No E-Mail"]
p_c
```

```text
np.float64(0.10616727682343002)
```

We can then plug this in along with our MDE (set at 0.02) and alpha:

```python
sample_size_two_proportion(p_c, mde, alpha)
```

```text
3173
```

To detect an effect size of 2 percentage points 80% of the time, we
would need a sample size of 3173. However, if we wanted to detect half
that, an MDE of 1 percentage point, we would need 4x the sample size, so
12217 people. So half the MDE, but quadruple the sample size! Likewise,
if we wanted an MDE of 4 percentage points, so double, we would only
need 851 people in our sample, about a quarter of the original 3173 or
73% fewer people.

## SRM Check

Before an experiment starts, we need to decide how to split the users
between the groups. For example, we can use 50/50, or three equal groups
(i.e 1/3 share each). A sample ratio mismatch (SRM) occurs when the real
group sizes are different from this plan.

We check for SRM at the start of the experiment and at regular intervals
during it. An SRM is an early warning. It can show that something in the
experiment is broken, for example the code that assigns users to groups.
When this occurs, the groups are possibly not comparable, and we cannot
trust the results.

SRM is a lot more common than you might think. Microsoft for example
estimates that approximately 6% of its experiments have an SRM.

Large experiments usually make small problems easy to see. For example,
say we plan a 50/50 split of 100,000 users, but we get 50,600 in control
and 49,400 in treatment. This difference is only 1.2%, but the p-value
is approximately 0.0001. This is not a false alarm. With this many
users, a difference of this size is very unlikely to occur by chance. It
is a genuine signal that we must find the cause for.

To check for SRM, we use a chi-square goodness-of-fit test. This test
compares the observed counts in each group with the counts that we
expect from the planned split. It tells us if the difference is likely
to be random chance.

Most teams use a strict limit: p \< 0.001. We check SRM in every
experiment, so a strict limit stops too many false alarms. If p \<
0.001, we stop the experiment, or we do not use its results. Then we
find and fix the cause before we run the experiment again.

**Our SRM check results:**

- 3-way split, expected share 1/3 for each group (64,000 users)

- Observed: Womens E-Mail 21,387, No E-Mail 21,306, Mens E-Mail 21,307

- Chi-square p = 0.90

- The observed counts are close to the expected counts. There is no sign
  of SRM, so we continue with the analysis.

## Checking for pre-existing differences

Before we check whether the email increased visits, we should check that
the two groups were similar at the start. Random assignment should
balance them, but sometimes the difference appears by chance. A non-zero
difference however doesn’t mean an automatic bias. So we test the
difference: a t-test on continuous covariates (history, recency) for
example. So if p \> 0.05, and the standardised mean difference (smd) is
small, the groups are generally well balanced:

```python
import scipy.stats
for col in ["history", "recency"]:
    diff = treatment[col].mean() - control[col].mean()
    _, p = scipy.stats.ttest_ind(control[col], treatment[col])
    smd = diff / np.sqrt((control[col].var() + treatment[col].var()) /2)
    print(f"{col}: diff={diff:.2f}, p={p:.2f}, smd={smd:.2f}")
```

```text
history: diff=1.65, p=0.50, smd=0.01
recency: diff=0.02, p=0.59, smd=0.01
```

So checking the pre-period balance between control and treatment on
history and recency and neither difference is statistically significant.

A key thing to note about p_values, specifically in this case but a
lesson that can be applied elsewhere. Here we note the p_value tells us
about the chance of observing a value as extreme as this if the null
hypothesis were true. So it tells us something about significance and
about chance, but doesn’t quite help us about uncertainty. More
specifically, it doesn’t really tell us how much that gap could move if
we ran the split again.  

## The z-test

A confidence interval shows the range of plausible values. A z-test is
normally used to then answer a simple yes or no question: is the
difference between the two groups too large to be explained by chance?

For two proportions, we can compare the treatment visit rate (*pt*) with
the control visit rate (*pc*). The formula is pretty straightforward:

``` math
z = \frac{p_{t} - p_{c}}{\text{SE}}
```

Under the null hypothesis, the two groups have the same true rate. So,
we need to use a pooled standard error:  
  
``` math
SE = \sqrt{p_{\text{pooled}}\left( 1 - p_{\text{pooled}} \right)\left( \frac{1}{n_{t}} + \frac{1}{n_{c}} \right)}
```

where $`p_{pooled} = \frac{success_{t} + success_{c}}{n_{t} + n_{c}}`$ .

A positive z means that the treatment rate is higher. For our one-sided
Hillstrom test, the p-value is the upper tail area, or in other words,
the probability of seeing a z this large if the null were true. In our
data:

- Control rate: 2262/21306 ≈ 0.1062

- Treatment rate: 3238 / 21387 ≈ 0.1514

- Z ≈ 13.95, one-sided *p \<* 0.001

So we reject the null hypothesis. The data give strong evidence that the
email increased the true visit rate.

So what’s the difference between this and a confidence interval? Well,
the z-test uses the pooled SE (standard error) under the null
hypothesis, and returns a p-value. The confidence interval uses the
unpooled SE and returns a range of plausible lift values. Both point to
the same conclusion!

## Lift, absolute and relative

The absolute lift is 4.52 percentage points: the Women's email raises
the visit rate from 10.62% to 15.14%. The relative lift is **42.6%**:
the visit rate is about 43% higher than the control rate. The absolute
lift is better for judging practical impact. The relative lift is better
for comparing this campaign with other campaigns that have a different
baseline.

The Wald 95% confidence interval for the absolute lift in the true visit
rate is \[0.039, 0.052\], or 3.9 to 5.2 percentage points. Since the
whole interval is above 0, we can conclude that the email effect is
positive and statistically significant. The 95% level refers to the
interval method which means that if we ran the split many times, 95% of
intervals built this way would contain the true lift, and not that the
probability that the email works. The interval is also narrow, about 1.3
percentage points wide, so our estimate is precise.

Another way to measure the uncertainty in the lift is bootstrapping. We
resample both groups with replacement thousands of times and compute the
difference in means each round. For a 95% confidence level, we take the
middle 95% of these resampled differences as our interval. If we
repeated the whole experiment 100 times, about 95 of the intervals built
this way would contain the true difference.

Can we narrow this further using pre-experiment data to reduce the noise
in the target metric? We’ll get to that later, when we explore variance
reduction properly with CUPED.

## Confidence Interval and Bootstrapping

A Wald confidence interval, named after Abraham Wald, is a quick way to
find those plausible range of values we talked about above.

Let’s code up a function to do this:

```python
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
```

We can easily extract the experiment measurements we need such as the
group counts, successes (sum) and means.

```python
lower, upper = wald_ci_diff(success_t, success_c, size_t, size_c)
print(f"the lower bound of our confidence interval is {lower:.3f} while the upper bound is {upper:.3f}")
```

```text
the lower bound of our confidence interval is 0.039 while the upper bound is 0.052
```

Calculating our actual absolute and relative lifts:

```python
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
```

```python
abs, rel = calculate_lift(success_t, success_c, size_t, size_c)
print(f"the absolute lift from our exp is {abs:.3f} while the relative_lift is {rel:.3f}")
```

```text
the absolute lift from our exp is 0.045 while the relative_lift is 0.426
```

## AA test and peeking

An AA test checks the test itself. We compare two groups that get the
same treatment. There is no true effect, so the test must find a
"significant" result only rarely: about 5% of the time when alpha is
0.05.

We use the No E-Mail group (21,306 users). No user in this group got an
email, so there is no true effect. In each round, we shuffle the users
and split them into two random halves. Then we run the z-test on the two
halves. We do this 2,000 times, with a new shuffle in each round. If we
shuffle only once, then every round would test the same two halves and
we wouldn’t actually learn anything useful.

When there is no true effect, every p-value between 0 and 1 is equally
likely. So p is below 0.05 in about 5% of rounds, and below 0.5 in about
50% of rounds. Our results show this: 5.35% of rounds had a p \< 0.05,
and 47.85% had a p \< 0.5. The test is well calibrated. If the false
alarm rate were actually much higher, for example 8% or more, we would
examine the split and test code first.

Peeking means you look at the results before the planned end of the
experiment. It is very tempting. Managers want to know if the experiment
works, and a good early result is exciting. The danger is that you stop
the experiment at the first "significant" result.

Each look gives chance one more opportunity to cross the line. If you
stop at the first win, the false alarm rate goes up. We simulated an
email with no effect on the Hillstrom No E-Mail group and checked the
results several times during the experiment:

- 1 look: 4.85% false alarms

- 5 looks: 14.15%

- 10 looks: 17.95%

- 20 looks: 22.65%

With 10 looks, the false alarm rate is more than 3 times the 5% that we
planned.

There are two safe methods:

1.  **Fixed duration.** Use a power analysis to set the sample size
    before the start. During the experiment, check only SRM and
    guardrail metrics. Make the decision once, at the end.

2.  **A sequential test.** Plan the number of looks before the start,
    and use a stricter alpha at each look. The total false alarm rate
    then stays at 5%.

## Conclusion for the team

The Women's email campaign increased website visits:

- Control visit rate: **10.62%**

- Treatment visit rate: **15.14%**

- Absolute lift: **4.52 percentage points**

- Relative lift: **42.6%**

- 95% Wald CI: **\[3.9, 5.2\] percentage points**

- One-sided z-test: **significant** ($`p < 0.001`$)

Advising the team, the conclusion would be that because the result is
significant, the recommendation is to roll out the email. A word of
caution, because the test is one-sided, we need to be careful about
cases where the email might cause harm. In these cases, it is useful to
setup a guardrail. Email unsubscribes would be the most obvious. Set a
threshold, based on past unsubscribe rates, and if it is crossed, the
team may want to reconsider continuing with the controlled experiment.

The group sizes match the expected split (SRM check passed). We also
know that the pre-period covariates, in our case recency and history,
are balanced across both groups so the lift is not caused by a
pre-existing gap (which would already be minimised by the randomisation
we did at the start before assignment of groups), and our AA test showed
that the test is well calibrated (5.35% false alarms at alpha 0.05).

The next step, I will explore in my next article, I’ll explore ways to
confirm relationships with the pre-period covariates, and ways of
reducing variance. The confidence interval is already narrow, but
“history” is a valid pre-experiment covariate. I will apply CUPED
(controlled experiment using pre experiment data) to reduce the variance
of our target variable, visit, and narrow the interval further but
without increasing our sample size.

