# Resilience operators: `ResilienceCore.linearise` for integral projection models.

# The mesh weights of a kernel's states. A MegaKernel stacks its states in the order of
# `keys(states)`, as `materialize` does.
function _kernel_weights(k::MegaKernel, ::Any)
    return reduce(vcat, [ResilienceCore.mesh_weights(k.states[s]) for s in keys(k.states)])
end
function _kernel_weights(
        ::AbstractIPMKernel,
        domain::StructuredPopulationCore.AbstractStateDomain
    )
    return ResilienceCore.mesh_weights(domain)
end
function _kernel_weights(::AbstractIPMKernel, domain::NamedTuple)
    return reduce(vcat, [ResilienceCore.mesh_weights(domain[s]) for s in keys(domain)])
end
function _kernel_weights(k, domain)
    return throw(ArgumentError("cannot find the mesh of an IPMProblem with domain $(typeof(domain))"))
end

"""
    linearise(prob::IPMProblem) -> ResilienceCore.ProjectionMatrix
    linearise(pi::PeriodicIPM)  -> ResilienceCore.PeriodicOperator

The projection operator of a density-independent, deterministic integral projection model
(or periodic operator for a [`PeriodicIPM`](@ref)), for the stability and transient metrics
of [ResilienceCore.jl](https://github.com/ecorecipes/ResilienceCore.jl)
(`growth_rate`, `resilience`, `reactivity`, `max_amplification`, `first_step_attenuation`,
`upper_inertia`, `lower_inertia`, …).

The kernel is discretised with `materialize`, and the operator carries the mesh weights of its
domain (`ResilienceCore.mesh_weights`: the bin width for each mesh point of a 1D domain, the
cell area `dx * dy` for a 2D `ProductDomain`, one for each discrete state), so its metrics
approximate those of the integral operator and converge as the mesh is refined.

Only such models have a single kernel or period map. A density-dependent `IPMProblem` is
linearised at a fixed point instead, with `linearise(to_discrete_problem(prob), n_star)`; a
stochastic one has a stochastic growth rate but no single spectrum. Both throw an
`ArgumentError`.
"""
function ResilienceCore.linearise(prob::IPMProblem)
    prob.density isa StructuredPopulationCore.DensityIndependent ||
        throw(
        ArgumentError(
            "a density-dependent IPM has no single kernel; linearise its map at a " *
                "fixed point instead, with `linearise(to_discrete_problem(prob), n_star)`"
        )
    )
    prob.stochasticity isa StructuredPopulationCore.Deterministic ||
        throw(ArgumentError("a stochastic IPM has no single kernel; use its stochastic growth rate"))
    K = Matrix{Float64}(materialize(prob.kernel))
    w = _kernel_weights(prob.kernel, prob.domain)
    length(w) == size(K, 1) ||
        throw(ArgumentError("the kernel has $(size(K, 1)) states but the domain $(length(w)) mesh points"))
    return ResilienceCore.ProjectionMatrix(K; weights = w)
end

function ResilienceCore.linearise(pi::PeriodicIPM)
    w = _kernel_weights(first(pi.kernels), pi.domain)
    parts = [
        ResilienceCore.ProjectionMatrix(Matrix{Float64}(materialize(k)); weights = w)
            for k in pi.kernels
    ]
    return ResilienceCore.PeriodicOperator(parts)
end
