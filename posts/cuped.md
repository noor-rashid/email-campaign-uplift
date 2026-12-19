# CUPED barely helps reduce variance in Hillstrom data, why?

In Part 1, the 95% Wald confidence interval for the absolute lift was
\[3.9, 5.2\] percentage points (pp). That interval is already quite
narrow: about 1.3 pp wide. So a natural next question is: can
pre-experiment data make it narrower?

I tried CUPED on the Hillstrom data and it barely moved. Variance went
from 0.11223 to 0.11178, which is a miniscule drop of 0.40%. The lift
went from 4.52 pp to 4.51 pp, and the standard error went from 0.3234 pp
to 0.3228 pp.

So CUPED did not hurt. But it did not help much either. This post
hopefully explains why, and when CUPED is really worth using. If you’ve
not read [Part 1](hillstrom-ab-test.md), it covers the experiment setup, the z-test, the
confidence interval, and the SRM/AA checks.

## Cuped at a glance

Try to imagine a group of runners with some very fast every week and
others quite slow every week. If you know each runner’s previous time
(say to run a mile), you can remove some part of the stable noise before
comparing this week’s time. This way, the effect of the training
programme becomes a lot easier to see.

CUPED (Deng, et al), does exactly the same thing for A/B tests. The idea
is straightforward: we use a pre-experiment covariate, $`X`$, to adjust
the target metric, $`Y`$. The covariate removes the part of $`Y`$ that
was already predictable before the test. What remains therefore is the
treatment effect plus less noise.

The key point is simple: CUPED can only remove variance that the
covariate explains. If the covariate is weak, CUPED will be weak too.

## Rules

CUPED requires two conditions on the covariate.

**Rule 1: The covariate must be measured before the test, and the
treatment must not affect it.** If the covariate is measured after
treatment, the adjustment can subtract part of the treatment effect.
That gives a biased answer. It may look more precise, but it is wrong.

**Rule 2: The covariate must be correlated with the outcome.**  
If the covariate is unrelated to the target metric, $`\theta`$ (theta)
will be close to zero. CUPED will do almost nothing. It will not harm
the result, but it will not reduce variance either.

In the Hillstrom data, “history” (the sum total spend for each user in
the preceding 12 months), is measured before the email and is not
affected by it. So it does pass rule 1. However, it only barely passes
rule 2. This is because historical spend for this dataset is barely
correlated with “visit”. In sum, this is the reason that CUPED barely
helps with Hillstrom.

## How it works

CUPED adjusts the target metric like this:

``` math
Y_{\text{adjusted}} = Y - \theta \cdot \left( X - \overline{X} \right)
```

Here $`Y`$is the target metric (“visit”), $`X`$is the covariate
(“history”), and $`\overline{X}`$ is the covariate mean. The parameter
$`\theta`$, theta, is the slope from an OLS regression of $`Y`$on $`X`$:

``` math
\theta = \frac{Cov\left( Y,X \right)}{Var(X)}
```

A useful way to read $`\theta`$ is: how much does $`Y`$move for one unit
of $`X`$? Centring $`X`$ around its mean keeps the mean of the adjusted
metric the same. The actual variance reduction stems from subtracting
$`\theta\left( X - \overline{X} \right)`$.

The variance of the adjusted metric is:

``` math
Var\left( Y - \theta\left( X - \overline{X} \right) \right) = Var(Y) - 2\theta Cov\left( Y,X \right) + \theta^{2}Var(X)
```

That expression has a U-shape in $`\theta`$. If $`\theta`$ is too small,
some correlated noise remains. If $`\theta`$ is too large, the
adjustment adds noise from $`X`$ itself. The bottom of the U is at the
OLS slope $`\theta^{*} = Cov\left( Y,X \right)/Var(X)`$.

![Variance ratio against θ on Hillstrom: a U shape with its minimum at the OLS slope](media/theta_variance_u.png)

*The y-axis is zoomed in: on Hillstrom, the best possible drop in
variance is only 0.4%.*

## Proof on synthetic data

Before trusting CUPED on real data, I tested it on synthetic data where
I already knew the answer. I generated:

``` math
y = 0.05x + \text{noise}
```

Then I applied CUPED with $`x`$ as the covariate. The estimated
$`\theta`$ was 0.0494, which is exactly the OLS slope, and close to the
true slope of 0.05 that I used to generate the data. The
variance ratio was 0.50: CUPED halved the variance.

I also ran a control case with an unrelated covariate. The variance
ratio was about 1.0. So CUPED did no harm when the covariate was
useless.

That is the sanity check I’d actually want from a variance-reduction
method: a large gain when the covariate is strong, and approximately no
change when the covariate is weak.

The code is in
[`cuped_theta` and `cuped_adjust`](../src/email_campaign_uplift/stats.py),
and the checks above are tests in
[`tests/test_cuped.py`](../tests/test_cuped.py).

## On Hillstrom

For Hillstrom, I used:

- $`Y`$: visit

- $`X`$: history

- $`\theta`$: estimated from the pooled data

The result was small:

| Metric         | Original  | CUPED-adjusted | Change |
|----------------|-----------|----------------|--------|
| Variance       | 0.11223   | 0.11178        | −0.40% |
| Absolute lift  | 4.52 pp   | 4.51 pp        | ~0     |
| Standard error | 0.3234 pp | 0.3228 pp      | ~0     |

So the confidence interval barely changed which is not a bug. It is the
expected result when the covariate is weak.

## R²

The correlation between history and visit is $`r = 0.063`$. Therefore:

``` math
R^{2} = {0.063}^{2} \approx 0.0040
```

That is about 0.4%. CUPED can only remove the share of variance that the
covariate explains. The observed variance drop is also about 0.4%.

Simply put, past spend does not predict website visits very well in this
dataset. So CUPED has very little signal to remove.

## Regression

If you know regression, there is a useful equivalence. Run OLS:

``` math
\text{visit} \sim \text{treated} + \text{history}\text{\_}\text{c}
```

where history_c is the centred version of the covariate, i.e. history -
mean(history). The coefficient on treated is the same as the
CUPED-adjusted lift. In my check, the absolute difference was below
$`10^{- 6}`$.

This is reassuring for mainly two reasons. First, CUPED is not some
magic method; it is regression with a pre-experiment covariate. Second,
teams can run it in practice as a regression with a treatment indicator
and centred covariates.

A note here on control-only vs pooled theta**.** You can estimate
$`\theta`$ from the control arm only or from the pooled arms. The lifts
were 4.5102 pp vs 4.5095 pp. The difference is really negligible. Pooled
theta uses more data and is a reasonable default when the covariate is
pre-treatment and balanced.

## When is it worth it?

At the optimal $`\theta`$, the variance ratio is approximately:

``` math
1 - \rho^{2}
```

where $`\rho`$ is the correlation between the covariate and the outcome.
The equivalent traffic multiplier is:

``` math
\frac{1}{1 - \rho^{2}}
```

So a stronger covariate gives a larger effective sample size:

| Correlation ρ | R² | Variance ratio | Equivalent traffic |
|---------------|------|----------------|--------------------|
| 0.3 | 9% | 0.91 | ×1.10 |
| 0.6 | 36% | 0.64 | ×1.56 |
| 0.9 | 81% | 0.19 | ×5.26 |
| Hillstrom: 0.063 | 0.4% | 0.996 | ×1.004 |

For Hillstrom, CUPED is like having about 0.4% more traffic which
explains why it really didn’t help.

The practical rule is to check the correlation or $`R^{2}\ `$between the
covariate and the outcome before the test. If it is weak, expect little.
If you have a strong pre-period covariate, such as past visits for a
visit metric, CUPED can be worth a lot.

## Post-treatment covariates

The most dangerous mistake one can make using CUPED is using a covariate
that the treatment can affect. For example, using conversion as the
covariate is wrong because the email can change conversion. That
violates Rule 1 that we discussed earlier.

So always check: was the covariate measured before treatment, and can
treatment change it? If not, do not use it in CUPED.

## Takeaways

- CUPED reduces variance only by the $`R^{2}`$of the covariate. Weak
  covariate means there will be a weak gain.

- Pick a covariate that is measured before the test and is not affected
  by treatment.

- Check the past correlation or $`R^{2}`$ before the test. If it is near
  zero, do not expect CUPED to narrow the interval.

- Never use a post-treatment variable such as conversion as a covariate.

- Next step: look for a stronger pre-period covariate, such as past
  visits if they were tracked.
