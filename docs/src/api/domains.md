# Domains

Domain types define the state space over which IPM kernels operate. All domain types and
discretisation utilities are re-exported from `StructuredPopulationCore`:

- **Types**: `AbstractStateDomain`, `ContinuousDomain`, `DiscreteDomain`, `ProductDomain`
  (multi-dimensional continuous state spaces such as host body size × pathogen load).
- **Quadrature & geometry**: `meshpoints`, `axis_meshpoints`, `meshweights`, `step_size`,
  `cell_measure`, `bounds`, `n_states`, `nstates`.
- **Multi-dimensional indexing & marginals**: `linear_to_cartesian`, `cartesian_to_linear`,
  `reshape_state`, `marginal`.
