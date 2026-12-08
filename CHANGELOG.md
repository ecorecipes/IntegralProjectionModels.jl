# Changelog

All notable changes to `IntegralProjectionModels.jl` are documented in this file.

## [0.2.2] - 2026-12-08

### Added
- Exact absorbing extinction probability support (`method = :pgf`) in `quasi_extinction(prob::IPMProblem; method = :mc, kernel_seq = nothing)` via `StructuredPopulationCore.extinction_pgf`:
  - Extracts the discretised survival-growth matrix `P` (`PKernel`) and fecundity matrix `F` (`FKernel`) using the exact same `materialize` mesh scaling (`h` in 1D, cell measures in 2D `ProductDomain`) as `demographic_step!`.
  - Supports stationary `DensityIndependent` + `Demographic` `IPMProblem`s and time-varying collections of decomposable kernels conditional on an explicit deterministic `kernel_seq`, under absorbing thresholds `0 < threshold <= 1` (strict `< threshold` on integer counts).
  - Returns an exact `QuasiExtinctionResult` with zero Monte Carlo variance, exact cumulative extinction curve over `0:H`, and exact conditional mean time to extinction.
  - Strictly throws typed `ArgumentError` / `DimensionMismatch` for density-dependent models, non-`Demographic` regimes, non-absorbing thresholds (`threshold > 1` or `threshold <= 0`), non-decomposable kernels (`CustomKernel`, `MatrixKernel`, `MegaKernel`), or unsupported environmental regimes (never silently falling back to Monte Carlo).
- Re-exported `extinction_pgf`, `demographic_moments`, and `demographic_step_covariance` from `StructuredPopulationCore` (`v0.1.6`).
- Added `method = :auto | :mc | :pgf` keyword and `se` / `method` diagnostics in `metadata` for `EcologicalInterfaces.evaluate_resilience(::PersistenceResilience, ::IPMProblem)`, automatically using exact zero-SE PGF when eligible (`DensityIndependent` + `Demographic` + absorbing `0 < threshold <= 1`).

### Fixed
- Replaced unseeded `Random.default_rng()` default in `EcologicalInterfaces.evaluate_resilience(::PersistenceResilience, ::IPMProblem)` with a deterministic seeded `Xoshiro(42)` RNG for reproducible calls, and recorded Monte Carlo binomial standard error `se = sqrt(p * (1 - p) / n_reps)` (or `0.0` under exact PGF) in `metadata`.

## [0.2.1] - 2026-12-01

### Added
- Added 2D `ProductDomain` IPMs, `PeriodicIPM`, MPM parity, Turing 0.50 compat, and `Ne`/resilience hooks.
- Formatted codebase with `Runic.jl` and enforced `Aqua.jl` + `JET.jl` checks in tests and CI.
