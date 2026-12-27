# Research notes: Quantitative Risk Engine

Measure portfolio loss distributions and identify how model assumptions affect tail-risk estimates.

## Methodology
A loss is the negative of the portfolio return, with weights interpreted as exposures. The empirical VaR is the inverse empirical CDF at confidence c; ES averages the worst (1-c) probability mass, including a fractional boundary observation. For a normal loss distribution the tail mean is mu + sigma phi(z)/(1-c), where z is the standard-normal quantile. EWMA updates covariance using the last return outer product, assuming a zero conditional mean. Block resampling preserves short-range dependence within blocks.

## Research evidence
- [Rockafellar and Uryasev (2000), Optimization of Conditional Value-at-Risk](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf). Explains the expected-tail-loss objective and its optimization representation. Our implementation handles finite empirical samples directly; not a reproduction of their experiments.
- [Rockafellar and Uryasev (2002), Conditional value-at-risk for general loss distributions](https://doi.org/10.1016/S0378-4266(02)00271-6). Generalizes the measure beyond continuous losses; this motivates fractional empirical tail mass.
- [J.P. Morgan / Reuters (1996), RiskMetrics technical document](https://www.msci.com/documents/10199/5915b101-4206-4ba0-aee2-3449d5c7e95a). Provides the EWMA convention. A decay of 0.94 is a choice, not a universal estimate.

## Interpretation and failure conditions
VaR does not describe losses beyond the threshold. Normal tails can underestimate skewed or heavy-tailed losses. Historical and bootstrap estimates rely on the sample being relevant to the future; short samples give sparse tail observations. The exact exception test assumes independent events, so clustered failures need a separate independence test. Linear scenarios cannot price nonlinear derivatives.

## Next experiment
Use a point-in-time return panel with delisting and dividend handling, freeze confidence levels, compare rolling historical and EWMA forecasts on unseen periods, and report breach clustering and stress sensitivity.
