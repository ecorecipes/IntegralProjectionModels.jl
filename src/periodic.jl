"""
Periodic (seasonal) integral projection models (Caswell 2001, Section 13.1).

Represents a cyclic sequence of `p` seasonal IPM kernels `[K_1, ..., K_p]` over
a common state domain (1D `ContinuousDomain`, multi-dimensional `ProductDomain`,
or multi-state `MegaKernel` domain), computing phase monodromy operators,
annual and per-step growth rates, periodic stable distributions, periodic
reproductive values, and seasonal kernel sensitivities and elasticities.
"""

"""
    PeriodicIPM{K, D}

A periodic (seasonal) integral projection model with `p` seasonal kernels
`[K_1, ..., K_p]` acting on `domain`.

# Fields
- `kernels::Vector{K}`: Seasonal IPM kernels (any `AbstractIPMKernel` or `MegaKernel`)
- `domain::D`: State domain (`ContinuousDomain`, `ProductDomain`, or `NamedTuple` of domains)
- `phase_names::Vector{Symbol}`: Labels for each seasonal phase
"""
struct PeriodicIPM{K, D}
    kernels::Vector{K}
    domain::D
    phase_names::Vector{Symbol}

    function PeriodicIPM{K, D}(
            kernels::Vector{K}, domain::D,
            phase_names::Vector{Symbol}
        ) where {K, D}
        isempty(kernels) && throw(ArgumentError("PeriodicIPM requires at least one kernel"))
        length(phase_names) == length(kernels) ||
            throw(DimensionMismatch("phase_names length ($(length(phase_names))) must match number of phases ($(length(kernels)))"))
        return new{K, D}(kernels, domain, phase_names)
    end
end

function PeriodicIPM(
        kernels::AbstractVector, domain;
        phase_names::Vector{Symbol} = Symbol[]
    )
    isempty(kernels) && throw(ArgumentError("PeriodicIPM requires at least one kernel"))
    ks = collect(kernels)
    p = length(ks)
    pnames = isempty(phase_names) ? [Symbol("phase_$k") for k in 1:p] : copy(phase_names)
    return PeriodicIPM{eltype(ks), typeof(domain)}(ks, domain, pnames)
end

function PeriodicIPM(kernels::AbstractVector; phase_names::Vector{Symbol} = Symbol[])
    isempty(kernels) && throw(ArgumentError("PeriodicIPM requires at least one kernel"))
    k1 = first(kernels)
    dom = k1 isa MegaKernel ? k1.states : _kernel_domain(k1)
    return PeriodicIPM(kernels, dom; phase_names = phase_names)
end

StructuredPopulationCore.period(pi::PeriodicIPM) = length(pi.kernels)
Base.length(pi::PeriodicIPM) = length(pi.kernels)

function Base.show(io::IO, pi::PeriodicIPM)
    return print(io, "PeriodicIPM(", period(pi), " phases, domain=", pi.domain, ")")
end

"""
    materialize(pi::PeriodicIPM) -> Vector{Matrix{Float64}}

Materialise every seasonal kernel of `pi` into its discretised transition matrix.
"""
function materialize(pi::PeriodicIPM)
    return [Matrix{Float64}(materialize(k)) for k in pi.kernels]
end

"""
    periodic_monodromy(pi::PeriodicIPM, phase::Int = 1)

Annual monodromy matrix
``B_{\\text{phase}} = K_{\\text{phase}-1} \\cdots K_1 K_p \\cdots K_{\\text{phase}}``
for one full seasonal cycle starting at `phase`.
"""
function StructuredPopulationCore.periodic_monodromy(pi::PeriodicIPM, phase::Int = 1)
    return periodic_monodromy(materialize(pi), phase)
end

"""
    lambda(pi::PeriodicIPM; per_step = false)

Periodic asymptotic growth rate: annual dominant eigenvalue
``\\lambda_{\\text{annual}} = \\rho(B_k)`` by default, or per-step
``\\lambda_{\\text{annual}}^{1/p}`` when `per_step = true`.
"""
function StructuredPopulationCore.lambda(pi::PeriodicIPM; per_step::Bool = false)
    λ_ann = lambda(periodic_monodromy(pi, 1))
    return per_step ? λ_ann^(1.0 / period(pi)) : λ_ann
end

"""
    stable_distribution(pi::PeriodicIPM, phase::Int)
    stable_distribution(pi::PeriodicIPM)

Periodic stable size/state distribution ``w^{(k)}`` at the start of `phase`, or
the vector `[w^(1), ..., w^(p)]` across all phases.
"""
function StructuredPopulationCore.stable_distribution(pi::PeriodicIPM, phase::Int)
    return stable_distribution(periodic_monodromy(pi, phase))
end

function StructuredPopulationCore.stable_distribution(pi::PeriodicIPM)
    mats = materialize(pi)
    return [stable_distribution(periodic_monodromy(mats, k)) for k in 1:period(pi)]
end

"""
    reproductive_value(pi::PeriodicIPM, phase::Int)
    reproductive_value(pi::PeriodicIPM)

Periodic reproductive value ``v^{(k)}`` at the start of `phase`, or the vector
`[v^(1), ..., v^(p)]` across all phases.
"""
function StructuredPopulationCore.reproductive_value(pi::PeriodicIPM, phase::Int)
    return reproductive_value(periodic_monodromy(pi, phase))
end

function StructuredPopulationCore.reproductive_value(pi::PeriodicIPM)
    mats = materialize(pi)
    return [reproductive_value(periodic_monodromy(mats, k)) for k in 1:period(pi)]
end

"""
    sensitivity(pi::PeriodicIPM, phase::Int)
    sensitivity(pi::PeriodicIPM)

Seasonal kernel sensitivity ``\\partial \\lambda_{\\text{annual}} / \\partial K_k``
for `phase`, or the vector `[S^(1), ..., S^(p)]` across all phases.
"""
function StructuredPopulationCore.sensitivity(pi::PeriodicIPM, phase::Int)
    return _periodic_phase_sensitivity(materialize(pi), phase)
end

function StructuredPopulationCore.sensitivity(pi::PeriodicIPM)
    mats = materialize(pi)
    return [_periodic_phase_sensitivity(mats, k) for k in 1:period(pi)]
end

"""
    elasticity(pi::PeriodicIPM, phase::Int)
    elasticity(pi::PeriodicIPM)

Seasonal kernel elasticity ``E^{(k)}`` (summing to 1 per phase) for `phase`, or
the vector `[E^(1), ..., E^(p)]` across all phases.
"""
function StructuredPopulationCore.elasticity(pi::PeriodicIPM, phase::Int)
    return _periodic_phase_elasticity(materialize(pi), phase)
end

function StructuredPopulationCore.elasticity(pi::PeriodicIPM)
    mats = materialize(pi)
    return [_periodic_phase_elasticity(mats, k) for k in 1:period(pi)]
end

function StructuredPopulationCore.damping_ratio(pi::PeriodicIPM)
    return damping_ratio(periodic_monodromy(pi, 1))
end

"""
    project(pi::PeriodicIPM, n0::AbstractVector, n_steps::Int;
            start_phase = 1, normalize = false) -> IPMSolution

Project an initial population distribution `n0` through `n_steps` seasonal
transitions of `pi`, starting at `start_phase`.
"""
function StructuredPopulationCore.project(
        pi::PeriodicIPM, n0::AbstractVector, n_steps::Int;
        start_phase::Int = 1, normalize::Bool = false
    )
    p = period(pi)
    1 <= start_phase <= p ||
        throw(ArgumentError("start_phase ($start_phase) must lie in 1:$p"))
    n_steps >= 0 || throw(ArgumentError("n_steps must be non-negative, got $n_steps"))

    mats = materialize(pi)
    n = size(mats[1], 1)
    length(n0) == n ||
        throw(DimensionMismatch("n0 length ($(length(n0))) must match kernel dimension ($n)"))

    u = Vector{Vector{Float64}}(undef, n_steps + 1)
    u[1] = Float64.(n0)
    lambdas = Vector{Float64}(undef, n_steps)
    used_kernels = Vector{Matrix{Float64}}(undef, n_steps)

    for t in 1:n_steps
        phase = mod1(start_phase + t - 1, p)
        K = mats[phase]
        used_kernels[t] = K
        u_next = K * u[t]
        prev_tot = sum(u[t])
        next_tot = sum(u_next)
        lambdas[t] = prev_tot > 0 ? next_tot / prev_tot : 0.0
        if normalize && next_tot > 0
            u_next ./= next_tot
        end
        u[t + 1] = u_next
    end

    ea = eigenanalysis_full(periodic_monodromy(mats, start_phase))
    return IPMSolution(collect(0:n_steps), u, used_kernels, ea, :Success, lambdas)
end
