# Experimental protocol

**Hypothesis:** Measure portfolio loss distributions and identify how model assumptions affect tail-risk estimates.

1. Freeze model, parameter values, data contract, and evaluation period before reviewing results.
2. Run analytical invariants and deterministic synthetic controls. Record every outcome, including negative results.
3. When empirical data is used, record provider, retrieval date, units, timestamps, transformations, licensing and hash. Reject missing or nonfinite observations unless a documented policy explicitly handles them.
4. Compare against a simple baseline. For time series, train only on information available at the decision timestamp; reserve a chronological final holdout.
5. Report uncertainty and sensitivity to assumptions. Do not infer live profitability from simulation.
6. Retain exact commands, dependency versions and JSON output. Link the commit responsible for each future experiment.

## Current evidence

- Local automated tests: 8 passing at the recorded run; see [test log](../results/tests.txt).
- Demo: [machine-readable output](../results/demo.json). Input classification: synthetic correlated normal returns; seed 42.
- Model limitations and next research steps: [research notes](RESEARCH.md).

## Experiment registry

All new empirical runs should record hypothesis, input provenance and hash, model commit, parameter values, benchmark, sample interval, evaluation criteria, results, limitations and follow-up. The bundled experiment is a deterministic functionality demonstration, not an independently replicated academic study.
