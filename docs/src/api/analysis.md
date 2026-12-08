# Analysis

Functions for analysing IPM solutions and kernels, including asymptotic growth rates,
net reproductive rate, sensitivity and elasticity, transient attenuation and inertia,
LTRE, Markov environments, quasi-extinction, and resilience linearisation.

## Demographic, Periodic, and LTRE Methods

```@docs
lambda
stable_distribution
reproductive_value
sensitivity
elasticity
net_repro_rate
ltre
ltre_random
linearise
quasi_extinction(::IPMProblem)
```

## Shared Core Analysis, Transient, Markov, and Quasi-Extinction Verbs

Re-exported from `StructuredPopulationCore` and extended for IPM kernels, problems, and
solutions:

- **Eigenanalysis and diagnostics**: `eigenanalysis_power`, `eigenanalysis_full`,
  `damping_ratio`, `stochastic_growth_rate`, `stoch_lambda`, `mean_kernel`,
  `is_irreducible`, `is_primitive`, `is_ergodic`, `area_under_curve`.
- **Transient attenuation and inertia (Stott et al. 2011)**:
  `first_step_amplification`, `attenuation_envelope`, `first_step_attenuation`,
  `max_attenuation`, `upper_inertia`, `lower_inertia`, `case_attenuation`,
  `case_inertia`, `transient_summary`.
- **Life Table Response Experiments (LTRE)**: `LTREResult`, `StochasticLTREResult`,
  `SNALTREResult`, `ExactLTREResult`, `RandomLTREResult`, `stochastic_ltre`, `sna_ltre`,
  `exact_ltre`, `gmatrix`.
- **Markov environments, quasi-extinction, and exact demographic operators**:
  `MarkovEnvironment`, `sample_next`, `sample_initial`, `simulate_environments`,
  `project_markov`, `QuasiExtinctionResult`, `quasi_extinction` (supporting both
  `method = :mc` and exact binned absorbing PGF `method = :pgf` on `IPMProblem`),
  `extinction_pgf`, `demographic_moments`, `demographic_step_covariance`.
