# Types & Traits

Trait types classify IPMs along several axes: simple vs. general structure, density
dependence, stochasticity, and projection method. All shared traits are re-exported from
`StructuredPopulationCore`:

- **Structure**: `AbstractProjectionStructure`, `AbstractContinuousStateStructure`,
  `AbstractIPMStructure`, `SimpleIPM`, `GeneralIPM`, `SimpleContinuousState`,
  `GeneralContinuousState`.
- **Density dependence**: `AbstractDensityDependence`, `DensityIndependent`,
  `DensityDependent`.
- **Stochasticity**: `AbstractStochasticity`, `Deterministic`,
  `StochasticKernelResampled`, `StochasticParameterResampled`, `Demographic`.
- **Solver & solution dispatch**: `DirectIteration`, `EigenAnalysis`,
  `AbstractProjectionSolution`.
