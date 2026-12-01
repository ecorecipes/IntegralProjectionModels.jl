module IntegralProjectionModels

using CommonSolve
using Distributions
using LinearAlgebra
using Random
using StructuredPopulationCore
using RecipesBase
using SciMLBase
using Statistics
using StatsFuns: logistic

# Resilience operators: `linearise` is ResilienceCore's function, extended in resilience.jl.
using ResilienceCore: ResilienceCore
using ResilienceCore: linearise

# EcologicalInterfaces adapter verbs: extended in ecological_interfaces.jl.
using EcologicalInterfaces: EcologicalInterfaces

# Functions shared across the stack are extended here rather than redefined, so that their
# names stay usable when several packages are loaded together.
import StructuredPopulationCore: left_kan_extension, right_kan_extension, stratify, coarsen,
                                 compose_from_uwd, demographic_ensemble, to_discrete_problem
import StructuredPopulationCore: net_repro_rate, period, periodic_monodromy, project,
                                 stochastic_growth_rate, quasi_extinction, ltre,
                                 ltre_random, stochastic_ltre,
                                 sna_ltre, exact_ltre
import StructuredPopulationCore: first_step_amplification, attenuation_envelope,
                                 first_step_attenuation, max_attenuation, upper_inertia,
                                 lower_inertia,
                                 case_attenuation, case_inertia, transient_summary
import StructuredPopulationCore: _periodic_phase_sensitivity, _periodic_phase_elasticity,
                                 _demographic_effective_size
import SciMLBase: remake
# The coupled-system data layer and its stepping engine are shared with
# MatrixProjectionModels.jl and live, unexported, in StructuredPopulationCore. They are
# imported here, extended where IPMs need it, and their public names exported below.
import StructuredPopulationCore: AbstractStateVariable, AbstractInteractionRule,
                                 AbstractScheduledEvent,
                                 PopulationComponent, PopulationSystem, Observable,
                                 PulseRelease, SingleDayRelease, SprayEvent,
                                 TransferRule, ReproductionRule, MortalityRule, CustomRule,
                                 get_state, set_state!, has_state,
                                 total_population, component_total, component_totals,
                                 inject!, remove_fraction!, apply_event!,
                                 component_stage_names, validate_component_model
import StructuredPopulationCore: AbstractDailySubstep, apply_substep!, StateUpdateSubstep,
                                 CustomSubstep,
                                 StageFlux, StageTransfer, RuleEffect,
                                 AbstractTransitionRule, apply_rule, CustomEvent,
                                 solve_coupled
import StructuredPopulationCore: _project_population, _ensure_unique_names,
                                 _require_vector_carriers

# Domain types (re-exported shared abstractions from StructuredPopulationCore)
export AbstractStateDomain, ContinuousDomain, DiscreteDomain, ProductDomain
export meshpoints, axis_meshpoints, meshweights, step_size, cell_measure, bounds
export n_states, nstates
export linear_to_cartesian, cartesian_to_linear, reshape_state, marginal

# Vital rate abstract types
include("vital_rates/abstract.jl")
export AbstractVitalRate, AbstractSurvivalRate, AbstractGrowthRate
export AbstractFecundityRate, AbstractRecruitmentRate

# Vital rate implementations
include("vital_rates/survival.jl")
export LinearSurvival, QuadraticSurvival, ConstantSurvival

include("vital_rates/growth.jl")
export NormalGrowth, LogNormalGrowth, mean_size

include("vital_rates/fecundity.jl")
export FecundityRate, LogisticFecundityRate, RecruitmentDistribution

include("vital_rates/custom.jl")
export CustomVitalRate

# Individual-level samplers for the vital-rate types (individual-based realizations)
include("individual_samplers.jl")

# Kernel types
include("kernels/abstract.jl")
export AbstractIPMKernel, AbstractSubKernel, KernelFamily, CC, CD, DC, DD

include("kernels/eviction.jl")
export EvictionCorrection, NoCorrection, TruncatedDistributions, DiscreteExtrema
export truncated_growth, truncated_recruit, apply_discrete_extrema!

include("kernels/subkernels.jl")
export PKernel, FKernel, CustomKernel, MatrixKernel

include("kernels/composed.jl")
export ComposedKernel, MegaKernel, ProductKernel

include("kernels/materialize.jl")
export materialize

# Trait types (re-exported shared abstractions from StructuredPopulationCore)
export AbstractIPMStructure, SimpleIPM, GeneralIPM
export AbstractContinuousStateStructure, SimpleContinuousState, GeneralContinuousState
# Re-export shared types from StructuredPopulationCore
export AbstractProjectionStructure
export AbstractDensityDependence, DensityIndependent, DensityDependent
export AbstractStochasticity, Deterministic, StochasticKernelResampled,
       StochasticParameterResampled, Demographic
export DirectIteration, EigenAnalysis

# Problem type
include("problems.jl")
export IPMProblem, remake

# Solve
include("solve.jl")
export IPMSolution, demographic_ensemble, project, stoch_lambda
# solve is re-exported via CommonSolve
using CommonSolve: solve
export solve

# Periodic IPM
include("periodic.jl")
export PeriodicIPM, period, periodic_monodromy

# Re-export shared analysis, LTRE, quasi-extinction, Markov, and transient metrics
include("analysis.jl")
export AbstractProjectionSolution
export eigenanalysis_power, eigenanalysis_full
export lambda, stable_distribution, reproductive_value
export sensitivity, elasticity, damping_ratio, net_repro_rate
export stochastic_growth_rate, mean_kernel
export is_irreducible, is_primitive, is_ergodic
export area_under_curve
export LTREResult, StochasticLTREResult, SNALTREResult
export ExactLTREResult, RandomLTREResult
export ltre, stochastic_ltre, sna_ltre
export ltre_random, exact_ltre, gmatrix
export QuasiExtinctionResult, quasi_extinction
export MarkovEnvironment, sample_next, sample_initial
export simulate_environments, project_markov
export first_step_amplification, attenuation_envelope
export first_step_attenuation, max_attenuation
export upper_inertia, lower_inertia
export case_attenuation, case_inertia
export transient_summary

# Coupled IPMs: several populations stepped together, on the engine shared with
# MatrixProjectionModels.jl
include("coupled.jl")
export DiscretizedKernel, CoupledIPMProblem, CoupledIPMSolution
export PopulationComponent, PopulationSystem, get_state, set_state!, has_state
export total_population, component_total, component_totals, inject!, remove_fraction!
export AbstractDailySubstep, apply_substep!, StateUpdateSubstep, CustomSubstep
export StageFlux, StageTransfer, RuleEffect, apply_rule, apply_event!
export AbstractTransitionRule, AbstractInteractionRule, AbstractScheduledEvent
export TransferRule, ReproductionRule, MortalityRule, CustomRule
export PulseRelease, SingleDayRelease, SprayEvent, CustomEvent, Observable

# Time-lagged models
include("time_lag.jl")
export LaggedKernel, expand_lag_kernels
# Re-export from StructuredPopulationCore
export TimeLagStructure, expand_lag_matrix, extract_lag_components
export augment_population, extract_population
export net_repro_rate_lagged, generation_time_lagged

# Age×size models
include("age_size.jl")
export AgeStructure, ages, n_ages, expand_age_kernels

# Categorical composition
include("categorical.jl")
export left_kan_extension, right_kan_extension, stratify, coarsen
export compose_kernels, compose_from_uwd

# SciML interface
include("sciml_interface.jl")
export to_discrete_problem

# Resilience operators (ResilienceCore)
include("resilience.jl")
export linearise

# EcologicalInterfaces adapter
include("ecological_interfaces.jl")

# Plotting
include("plotting.jl")

# Utilities
include("utils.jl")
export rate_to_proportion, proportion_to_rate
export uniform_population, point_population, normal_population

# Turing extension stub
"""
    ipm_from_posterior(chain, domain::ContinuousDomain;
                       samples=nothing, recruit_mean=0.0, recruit_sd=1.0,
                       establishment_prob=1.0, n0=nothing, tspan=(0, 100),
                       rng=Random.default_rng()) -> Vector{IPMProblem}

Construct a vector of [`IPMProblem`](@ref) instances from posterior draws in
`chain` (provided by `IntegralProjectionModelsTuringExt` when `Turing` is loaded).
"""
function ipm_from_posterior end
export ipm_from_posterior

# PADRINO database integration (stubs; full implementation via extension)
include("padrino.jl")
export PadrinoDB, PadrinoModel
export pdb_download, pdb_load, pdb_save
export pdb_subset, pdb_species, pdb_citations, pdb_metadata, pdb_test_targets
export pdb_make_proto_ipm, pdb_make_ipm, pdb_validate

end # module
