# Problem & Solution

The `IPMProblem` and `IPMSolution` types follow the SciML problem/solve convention.
Construct a problem, solve or project it, then extract demographic and resilience results.

```@docs
IPMProblem
remake
IPMSolution
solve
project
demographic_ensemble
ipm_from_posterior
```

## Coupled IPMs

Several populations, each an IPM, stepped together on the coupled-system engine that
`StructuredPopulationCore` shares with `MatrixProjectionModels.jl`.

```@docs
CoupledIPMProblem
CoupledIPMSolution
```

Shared coupled-system types and verbs re-exported from `StructuredPopulationCore`:
`PopulationComponent`, `PopulationSystem`, `Observable`, `get_state`, `set_state!`,
`has_state`, `total_population`, `component_total`, `component_totals`, `inject!`,
`remove_fraction!`, `AbstractDailySubstep`, `apply_substep!`, `StateUpdateSubstep`,
`CustomSubstep`, `StageFlux`, `StageTransfer`, `RuleEffect`, `AbstractTransitionRule`,
`AbstractInteractionRule`, `AbstractScheduledEvent`, `apply_rule`, `apply_event!`,
`TransferRule`, `ReproductionRule`, `MortalityRule`, `CustomRule`, `PulseRelease`,
`SingleDayRelease`, `SprayEvent`, `CustomEvent`.
