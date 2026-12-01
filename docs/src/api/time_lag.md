# Time-Lag Models

Support for IPMs with time-lagged state variables, where an individual's demographic
rates depend on its state at previous time steps.

```@docs
LaggedKernel
expand_lag_kernels
```

Shared time-lag utilities re-exported from `StructuredPopulationCore`:
`TimeLagStructure`, `expand_lag_matrix`, `extract_lag_components`, `augment_population`,
`extract_population`, `net_repro_rate_lagged`, `generation_time_lagged`.
