"""
Demographic analysis, LTRE, net reproductive rate, and Stott et al. (2011)
transient metrics for integral projection models (1D, 2D `ProductDomain`, and
general `MegaKernel`).
"""

const _IPMKernelLike = Union{AbstractIPMKernel,MegaKernel}

function _ipm_matrix(x::_IPMKernelLike)
    return Matrix{Float64}(materialize(x))
end

function _ipm_matrix(prob::IPMProblem)
    prob.density isa DensityIndependent ||
        throw(ArgumentError("expected a density-independent IPMProblem"))
    prob.stochasticity isa Deterministic ||
        throw(ArgumentError("expected a deterministic IPMProblem"))
    return Matrix{Float64}(materialize(prob.kernel))
end

function _ipm_matrix(sol::IPMSolution)
    K = sol.kernel_matrices
    K isa AbstractMatrix && return Matrix{Float64}(K)
    K isa AbstractVector && !isempty(K) && return Matrix{Float64}(mean(K))
    return error("No kernel matrix available in IPMSolution")
end

# --- Direct asymptotic eigenanalysis on kernels & deterministic problems ---

StructuredPopulationCore.lambda(k::_IPMKernelLike) = lambda(_ipm_matrix(k))
StructuredPopulationCore.lambda(prob::IPMProblem) = lambda(_ipm_matrix(prob))

function StructuredPopulationCore.stable_distribution(k::_IPMKernelLike)
    return stable_distribution(_ipm_matrix(k))
end
function StructuredPopulationCore.stable_distribution(prob::IPMProblem)
    return stable_distribution(_ipm_matrix(prob))
end

function StructuredPopulationCore.reproductive_value(k::_IPMKernelLike)
    return reproductive_value(_ipm_matrix(k))
end
function StructuredPopulationCore.reproductive_value(prob::IPMProblem)
    return reproductive_value(_ipm_matrix(prob))
end

StructuredPopulationCore.sensitivity(k::_IPMKernelLike) = sensitivity(_ipm_matrix(k))
StructuredPopulationCore.sensitivity(prob::IPMProblem) = sensitivity(_ipm_matrix(prob))

StructuredPopulationCore.elasticity(k::_IPMKernelLike) = elasticity(_ipm_matrix(k))
StructuredPopulationCore.elasticity(prob::IPMProblem) = elasticity(_ipm_matrix(prob))

StructuredPopulationCore.damping_ratio(k::_IPMKernelLike) = damping_ratio(_ipm_matrix(k))
StructuredPopulationCore.damping_ratio(prob::IPMProblem) = damping_ratio(_ipm_matrix(prob))

# --- Net reproductive rate R0 (fundamental operator F * (I - P)^(-1)) ---

function _ipm_r0_from_pf(P::Matrix{Float64}, F::Matrix{Float64})
    size(P) == size(F) ||
        throw(DimensionMismatch("P $(size(P)) and F $(size(F)) must have matching dimensions"))
    n = size(P, 1)
    ρP = maximum(abs, eigvals(P))
    ρP >= 1.0 - 1e-12 && return Inf
    ImP = Matrix{Float64}(I, n, n) - P
    lu_imp = lu(ImP; check=false)
    issuccess(lu_imp) || return Inf
    N = inv(lu_imp)
    R = F * N
    all(isfinite, R) || return NaN
    return maximum(abs, eigvals(R))
end

"""
    net_repro_rate(P::AbstractIPMKernel, F::AbstractIPMKernel)
    net_repro_rate(k::ComposedKernel)
    net_repro_rate(prob::IPMProblem)

Compute the net reproductive rate ``R_0 = \\rho(F (I - P)^{-1})`` for an
integral projection model (1D `ContinuousDomain`, 2D `ProductDomain`, or
`MegaKernel`) using the next-generation operator ``F (I - P)^{-1}``
(Ellner, Childs & Rees 2016).
"""
function StructuredPopulationCore.net_repro_rate(P::_IPMKernelLike, F::_IPMKernelLike)
    return _ipm_r0_from_pf(_ipm_matrix(P), _ipm_matrix(F))
end

function StructuredPopulationCore.net_repro_rate(k::ComposedKernel)
    P, F = _survival_fecundity_matrices(k)
    return _ipm_r0_from_pf(P, F)
end

function StructuredPopulationCore.net_repro_rate(prob::IPMProblem)
    return net_repro_rate(prob.kernel)
end

# --- Life Table Response Experiments (LTRE) for IPMs ---

"""
    ltre(treatment::AbstractIPMKernel, reference::AbstractIPMKernel; method = :midpoint)
    ltre(treatment::IPMProblem, reference::IPMProblem; method = :midpoint)
    ltre(treatment::IPMSolution, reference::IPMSolution; method = :midpoint)

Fixed-design Life Table Response Experiment (LTRE) comparing two IPM kernels,
problems, or solutions via their discretised projection matrices.
"""
function StructuredPopulationCore.ltre(treatment::_IPMKernelLike, reference::_IPMKernelLike;
                                       method::Symbol=:midpoint)
    return ltre(_ipm_matrix(treatment), _ipm_matrix(reference); method=method)
end

function StructuredPopulationCore.ltre(treatment::IPMProblem, reference::IPMProblem;
                                       method::Symbol=:midpoint)
    return ltre(_ipm_matrix(treatment), _ipm_matrix(reference); method=method)
end

function StructuredPopulationCore.ltre(treatment::IPMSolution, reference::IPMSolution;
                                       method::Symbol=:midpoint)
    return ltre(_ipm_matrix(treatment), _ipm_matrix(reference); method=method)
end

function StructuredPopulationCore.ltre(treatments::AbstractVector{<:Union{_IPMKernelLike,
                                                                          IPMProblem}},
                                       reference::Union{_IPMKernelLike,IPMProblem};
                                       method::Symbol=:midpoint)
    ref_mat = _ipm_matrix(reference)
    return [ltre(_ipm_matrix(t), ref_mat; method=method) for t in treatments]
end

function StructuredPopulationCore.ltre(kernels::AbstractVector{<:Union{_IPMKernelLike,
                                                                       IPMProblem}};
                                       ref::Union{Symbol,Int}=:mean,
                                       method::Symbol=:midpoint)
    return ltre([_ipm_matrix(k) for k in kernels]; ref=ref, method=method)
end

"""
    ltre_random(kernels::AbstractVector{<:Union{AbstractIPMKernel, MegaKernel, IPMProblem}})

Random-design Life Table Response Experiment (LTRE) across a collection of IPM
kernels or deterministic `IPMProblem`s, decomposing `Var(λ)` into kernel-element
variance and covariance contributions.
"""
function StructuredPopulationCore.ltre_random(kernels::AbstractVector{<:Union{_IPMKernelLike,
                                                                              IPMProblem}})
    return ltre_random([_ipm_matrix(k) for k in kernels])
end

function StructuredPopulationCore.stochastic_ltre(treatment_kernels::AbstractVector{<:Union{_IPMKernelLike,
                                                                                            IPMProblem}},
                                                  reference_kernels::AbstractVector{<:Union{_IPMKernelLike,
                                                                                            IPMProblem}};
                                                  kwargs...)
    return stochastic_ltre([_ipm_matrix(k) for k in treatment_kernels],
                           [_ipm_matrix(k) for k in reference_kernels]; kwargs...)
end

function StructuredPopulationCore.sna_ltre(treatment_kernels::AbstractVector{<:Union{_IPMKernelLike,
                                                                                     IPMProblem}},
                                           reference_kernels::AbstractVector{<:Union{_IPMKernelLike,
                                                                                     IPMProblem}})
    return sna_ltre([_ipm_matrix(k) for k in treatment_kernels],
                    [_ipm_matrix(k) for k in reference_kernels])
end

function StructuredPopulationCore.exact_ltre(treatment::_IPMKernelLike,
                                             reference::_IPMKernelLike;
                                             kwargs...)
    return exact_ltre(_ipm_matrix(treatment), _ipm_matrix(reference); kwargs...)
end

function StructuredPopulationCore.exact_ltre(treatment::IPMProblem, reference::IPMProblem;
                                             kwargs...)
    return exact_ltre(_ipm_matrix(treatment), _ipm_matrix(reference); kwargs...)
end

# --- Transient attenuation & inertia (Stott et al. 2011) for IPMs ---

function _ipm_projection_op(k::MegaKernel)
    return ResilienceCore.ProjectionMatrix(_ipm_matrix(k);
                                           weights=_kernel_weights(k, k.states))
end

function _ipm_projection_op(k::AbstractIPMKernel)
    return ResilienceCore.ProjectionMatrix(_ipm_matrix(k))
end

function _ipm_projection_op(prob::IPMProblem)
    return ResilienceCore.linearise(prob)
end

function StructuredPopulationCore.first_step_amplification(k::_IPMKernelLike)
    return first_step_amplification(_ipm_projection_op(k))
end
function StructuredPopulationCore.first_step_amplification(prob::IPMProblem)
    return first_step_amplification(_ipm_projection_op(prob))
end

function StructuredPopulationCore.attenuation_envelope(k::_IPMKernelLike, t::Integer)
    return attenuation_envelope(_ipm_projection_op(k), t)
end
function StructuredPopulationCore.attenuation_envelope(prob::IPMProblem, t::Integer)
    return attenuation_envelope(_ipm_projection_op(prob), t)
end

function StructuredPopulationCore.first_step_attenuation(k::_IPMKernelLike)
    return first_step_attenuation(_ipm_projection_op(k))
end
function StructuredPopulationCore.first_step_attenuation(prob::IPMProblem)
    return first_step_attenuation(_ipm_projection_op(prob))
end

function StructuredPopulationCore.max_attenuation(k::_IPMKernelLike; kwargs...)
    return max_attenuation(_ipm_projection_op(k); kwargs...)
end
function StructuredPopulationCore.max_attenuation(prob::IPMProblem; kwargs...)
    return max_attenuation(_ipm_projection_op(prob); kwargs...)
end

function StructuredPopulationCore.upper_inertia(k::_IPMKernelLike)
    return upper_inertia(_ipm_projection_op(k))
end
function StructuredPopulationCore.upper_inertia(prob::IPMProblem)
    return upper_inertia(_ipm_projection_op(prob))
end

function StructuredPopulationCore.lower_inertia(k::_IPMKernelLike)
    return lower_inertia(_ipm_projection_op(k))
end
function StructuredPopulationCore.lower_inertia(prob::IPMProblem)
    return lower_inertia(_ipm_projection_op(prob))
end

function StructuredPopulationCore.case_inertia(k::_IPMKernelLike, n0::AbstractVector)
    return case_inertia(_ipm_projection_op(k), n0)
end
function StructuredPopulationCore.case_inertia(prob::IPMProblem, n0::AbstractVector=prob.n0)
    return case_inertia(_ipm_projection_op(prob), n0)
end

function StructuredPopulationCore.case_attenuation(k::_IPMKernelLike, n0::AbstractVector;
                                                   kwargs...)
    return case_attenuation(_ipm_projection_op(k), n0; kwargs...)
end
function StructuredPopulationCore.case_attenuation(prob::IPMProblem,
                                                   n0::AbstractVector=prob.n0; kwargs...)
    return case_attenuation(_ipm_projection_op(prob), n0; kwargs...)
end

function StructuredPopulationCore.transient_summary(k::_IPMKernelLike,
                                                    n0::Union{AbstractVector,Nothing}=nothing;
                                                    kwargs...)
    return transient_summary(_ipm_projection_op(k), n0; kwargs...)
end
function StructuredPopulationCore.transient_summary(prob::IPMProblem,
                                                    n0::Union{AbstractVector,Nothing}=prob.n0;
                                                    kwargs...)
    return transient_summary(_ipm_projection_op(prob), n0; kwargs...)
end
