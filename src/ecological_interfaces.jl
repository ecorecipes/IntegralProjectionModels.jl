"""
EcologicalInterfaces.jl adapter for IntegralProjectionModels.jl.

Implements `with_parameters`, `apply_action`, `simulate`, and `outcome`
for `IPMProblem` and `IPMSolution`, enabling direct integration with
`DecisionAnalysis.jl` without depending on it.
"""

# ------------------------------------------------------------------------------
# Internal non-mutating vital-rate & kernel update helpers
# ------------------------------------------------------------------------------

function _validate_ipm_harvest(h::Real)
    (0.0 <= h <= 1.0) || throw(ArgumentError("harvest fraction must lie in [0, 1], got $h"))
    return nothing
end

function _validate_ipm_harvest(h::AbstractVector)
    all(x -> 0.0 <= x <= 1.0, h) ||
        throw(ArgumentError("all harvest fractions must lie in [0, 1], got $h"))
    return nothing
end

_validate_ipm_harvest(::Function) = nothing

function _update_survival(s::LinearSurvival, θ::NamedTuple)
    int = haskey(θ, :s_int) ? θ.s_int :
          (haskey(θ, :survival_intercept) ? θ.survival_intercept : s.intercept)
    slp = haskey(θ, :s_slope) ? θ.s_slope :
          (haskey(θ, :survival_slope) ? θ.survival_slope : s.slope)
    return LinearSurvival(int, slp)
end

function _update_survival(s::QuadraticSurvival, θ::NamedTuple)
    int = haskey(θ, :s_int) ? θ.s_int :
          (haskey(θ, :survival_intercept) ? θ.survival_intercept : s.intercept)
    slp = haskey(θ, :s_slope) ? θ.s_slope :
          (haskey(θ, :survival_slope) ? θ.survival_slope : s.slope)
    qd = haskey(θ, :s_quad) ? θ.s_quad :
         (haskey(θ, :survival_quadratic) ? θ.survival_quadratic : s.quadratic)
    return QuadraticSurvival(int, slp, qd)
end

function _update_survival(s::ConstantSurvival, θ::NamedTuple)
    pr = haskey(θ, :s_prob) ? θ.s_prob :
         (haskey(θ, :survival_prob) ? θ.survival_prob : s.prob)
    return ConstantSurvival(pr)
end

_update_survival(s, ::NamedTuple) = s

function _scale_survival(s, factor::Real)
    f = Float64(factor)
    if s isa ConstantSurvival
        return ConstantSurvival(clamp(f * Float64(s.prob), 0.0, 1.0))
    end
    return CustomVitalRate(z -> clamp(f * Float64(s(z)), 0.0, 1.0))
end

function _scale_survival(s, h_fn::Function)
    return CustomVitalRate(z -> clamp((1.0 - Float64(h_fn(z))) * Float64(s(z)), 0.0, 1.0))
end

function _update_growth(g::NormalGrowth, θ::NamedTuple)
    int = haskey(θ, :g_int) ? θ.g_int :
          (haskey(θ, :growth_intercept) ? θ.growth_intercept : g.intercept)
    slp = haskey(θ, :g_slope) ? θ.g_slope :
          (haskey(θ, :growth_slope) ? θ.growth_slope : g.slope)
    sig = haskey(θ, :g_sigma) ? θ.g_sigma :
          (haskey(θ, :growth_sigma) ? θ.growth_sigma : g.sigma)
    return NormalGrowth(int, slp, sig)
end

function _update_growth(g::LogNormalGrowth, θ::NamedTuple)
    int = haskey(θ, :g_int) ? θ.g_int :
          (haskey(θ, :growth_intercept) ? θ.growth_intercept : g.intercept)
    slp = haskey(θ, :g_slope) ? θ.g_slope :
          (haskey(θ, :growth_slope) ? θ.growth_slope : g.slope)
    sig = haskey(θ, :g_sigma) ? θ.g_sigma :
          (haskey(θ, :growth_sigma) ? θ.growth_sigma : g.sigma)
    return LogNormalGrowth(int, slp, sig)
end

_update_growth(g, ::NamedTuple) = g

function _update_fecundity(f::FecundityRate, θ::NamedTuple)
    int = haskey(θ, :f_int) ? θ.f_int :
          (haskey(θ, :fecundity_intercept) ? θ.fecundity_intercept : f.intercept)
    slp = haskey(θ, :f_slope) ? θ.f_slope :
          (haskey(θ, :fecundity_slope) ? θ.fecundity_slope : f.slope)
    rm = haskey(θ, :recruit_mean) ? θ.recruit_mean : f.recruit_mean
    rs = haskey(θ, :recruit_sd) ? θ.recruit_sd : f.recruit_sd
    ep = haskey(θ, :establishment_prob) ? θ.establishment_prob : f.establishment_prob
    return FecundityRate(int, slp, rm, rs, ep)
end

function _update_fecundity(f::LogisticFecundityRate, θ::NamedTuple)
    ri = haskey(θ, :repr_int) ? θ.repr_int : f.repr_int
    rs = haskey(θ, :repr_slope) ? θ.repr_slope : f.repr_slope
    si = haskey(θ, :seed_int) ? θ.seed_int : (haskey(θ, :f_int) ? θ.f_int : f.seed_int)
    ss = haskey(θ, :seed_slope) ? θ.seed_slope :
         (haskey(θ, :f_slope) ? θ.f_slope : f.seed_slope)
    rm = haskey(θ, :recruit_mean) ? θ.recruit_mean : f.recruit_mean
    rd = haskey(θ, :recruit_sd) ? θ.recruit_sd : f.recruit_sd
    return LogisticFecundityRate(ri, rs, si, ss, rm, rd)
end

function _update_fecundity(r::RecruitmentDistribution, θ::NamedTuple)
    rm = haskey(θ, :recruit_mean) ? θ.recruit_mean : r.mean
    rs = haskey(θ, :recruit_sd) ? θ.recruit_sd : r.sd
    return RecruitmentDistribution(rm, rs)
end

_update_fecundity(f, ::NamedTuple) = f

struct _ScaledFecundity{F,S} <: AbstractFecundityRate
    base::F
    scale_fn::S
end

(sf::_ScaledFecundity)(z_prime, z) = Float64(sf.scale_fn(z)) * Float64(sf.base(z_prime, z))

function _fecundity_components(sf::_ScaledFecundity, z)
    comp = _fecundity_components(sf.base, z)
    comp === nothing && return nothing
    expected, r_mean, r_sd = comp
    return (Float64(sf.scale_fn(z)) * expected, r_mean, r_sd)
end

function _scale_fecundity(f::FecundityRate, factor::Real)
    return FecundityRate(f.intercept, f.slope, f.recruit_mean, f.recruit_sd,
                         Float64(f.establishment_prob) * Float64(factor))
end

function _scale_fecundity(f, factor::Real)
    c = Float64(factor)
    return _ScaledFecundity(f, _ -> c)
end

function _scale_fecundity(f, h_fn::Function)
    return _ScaledFecundity(f, z -> max(0.0, 1.0 - Float64(h_fn(z))))
end

function _apply_ipm_kernel_mod(k::PKernel, mod::NamedTuple)
    s = _update_survival(k.survival, mod)
    g = _update_growth(k.growth, mod)

    for skey in (:survival_scale, :survival_multiplier, :kernel_scale, :scale)
        if haskey(mod, skey)
            s = _scale_survival(s, getfield(mod, skey))
        end
    end

    for hkey in (:harvest, :harvest_fraction, :cull, :cull_fraction)
        if haskey(mod, hkey)
            h = getfield(mod, hkey)
            _validate_ipm_harvest(h)
            if h isa Real
                s = _scale_survival(s, 1.0 - Float64(h))
            elseif h isa Function
                s = _scale_survival(s, h)
            elseif h isa AbstractVector
                M = materialize(PKernel(s, g, k.domain; eviction=k.eviction))
                return MatrixKernel(M * Diagonal(1.0 .- Float64.(h)))
            end
        end
    end

    return PKernel(s, g, k.domain; eviction=k.eviction)
end

function _apply_ipm_kernel_mod(k::FKernel, mod::NamedTuple)
    f = _update_fecundity(k.fecundity, mod)

    for skey in (:fecundity_scale, :fecundity_multiplier, :kernel_scale, :scale)
        if haskey(mod, skey)
            f = _scale_fecundity(f, getfield(mod, skey))
        end
    end

    for hkey in (:harvest, :harvest_fraction, :cull, :cull_fraction)
        if haskey(mod, hkey)
            h = getfield(mod, hkey)
            _validate_ipm_harvest(h)
            if h isa Real
                f = _scale_fecundity(f, 1.0 - Float64(h))
            elseif h isa Function
                f = _scale_fecundity(f, h)
            elseif h isa AbstractVector
                M = materialize(FKernel(f, k.domain; eviction=k.eviction))
                return MatrixKernel(M * Diagonal(1.0 .- Float64.(h)))
            end
        end
    end

    return FKernel(f, k.domain; eviction=k.eviction)
end

function _apply_ipm_kernel_mod(k::ComposedKernel, mod::NamedTuple)
    new_subs = map(sub -> _apply_ipm_kernel_mod(sub, mod), k.subkernels)
    return ComposedKernel(new_subs)
end

function _apply_ipm_kernel_mod(k::MatrixKernel, mod::NamedTuple)
    M = Matrix{Float64}(k.matrix)
    for skey in (:kernel_scale, :scale, :survival_scale, :survival_multiplier)
        if haskey(mod, skey)
            M = M .* Float64(getfield(mod, skey))
        end
    end
    for hkey in (:harvest, :harvest_fraction, :cull, :cull_fraction)
        if haskey(mod, hkey)
            h = getfield(mod, hkey)
            _validate_ipm_harvest(h)
            if h isa Real
                M = M .* (1.0 - Float64(h))
            elseif h isa AbstractVector
                M = M * Diagonal(1.0 .- Float64.(h))
            end
        end
    end
    return MatrixKernel(M)
end

function _apply_ipm_kernel_mod(M::AbstractMatrix, mod::NamedTuple)
    return _apply_ipm_kernel_mod(MatrixKernel(M), mod).matrix
end

function _apply_ipm_kernel_mod(ks::AbstractVector, mod::NamedTuple)
    return [_apply_ipm_kernel_mod(k, mod) for k in ks]
end

function _apply_ipm_kernel_mod(ks::Tuple, mod::NamedTuple)
    return Tuple(_apply_ipm_kernel_mod(k, mod) for k in ks)
end

function _apply_ipm_kernel_mod(k::CustomKernel, mod::NamedTuple)
    factor = 1.0
    for skey in (:kernel_scale, :scale)
        if haskey(mod, skey)
            factor *= Float64(getfield(mod, skey))
        end
    end
    for hkey in (:harvest, :harvest_fraction, :cull, :cull_fraction)
        if haskey(mod, hkey)
            h = getfield(mod, hkey)
            _validate_ipm_harvest(h)
            if h isa Real
                factor *= (1.0 - Float64(h))
            elseif h isa Function
                orig = k.func
                c = factor
                return CustomKernel((zp, z) -> c * max(0.0, 1.0 - Float64(h(z))) *
                                               orig(zp, z),
                                    k.domain; family=k.family, eviction=k.eviction)
            end
        end
    end
    factor == 1.0 && return k
    orig = k.func
    return CustomKernel((zp, z) -> factor * orig(zp, z),
                        k.domain; family=k.family, eviction=k.eviction)
end

function _apply_ipm_kernel_mod(f::Function, mod::NamedTuple)
    return (args...) -> _apply_ipm_kernel_mod(f(args...), mod)
end

_apply_ipm_kernel_mod(k, ::NamedTuple) = k

function _merge_ipm_params(old_p, new_nt::NamedTuple)
    isempty(new_nt) && return old_p
    if old_p === nothing
        return new_nt
    elseif old_p isa NamedTuple
        return merge(old_p, new_nt)
    elseif old_p isa AbstractDict
        merged = copy(old_p)
        for (k, v) in pairs(new_nt)
            merged[k] = v
        end
        return merged
    else
        return new_nt
    end
end

const _IPM_KERNEL_MOD_KEYS = (:s_int, :s_slope, :s_quad, :s_prob,
                              :survival_intercept, :survival_slope, :survival_quadratic,
                              :survival_prob,
                              :survival_scale, :survival_multiplier,
                              :g_int, :g_slope, :g_sigma,
                              :growth_intercept, :growth_slope, :growth_sigma,
                              :f_int, :f_slope, :repr_int, :repr_slope, :seed_int,
                              :seed_slope,
                              :fecundity_intercept, :fecundity_slope, :recruit_mean,
                              :recruit_sd, :establishment_prob,
                              :fecundity_scale, :fecundity_multiplier,
                              :kernel_scale, :scale,
                              :harvest, :harvest_fraction, :cull, :cull_fraction)

function _apply_ipm_supplementation(n0::AbstractVector, domain, supp::Real)
    supp >= 0 ||
        throw(ArgumentError("supplementation amount must be nonnegative, got $supp"))
    out = Float64.(n0)
    out .+= Float64(supp) / length(out)
    return out
end

function _apply_ipm_supplementation(n0::AbstractVector, domain, supp::AbstractVector)
    length(supp) == length(n0) ||
        throw(DimensionMismatch("supplementation vector length ($(length(supp))) must match n0 length ($(length(n0)))"))
    all(x -> x >= 0, supp) ||
        throw(ArgumentError("supplementation amounts must be nonnegative"))
    return Float64.(n0) .+ Float64.(supp)
end

function _apply_ipm_supplementation(n0::AbstractVector, domain::ContinuousDomain,
                                    supp::NamedTuple)
    amount = Float64(supp.amount)
    amount >= 0 ||
        throw(ArgumentError("supplementation amount must be nonnegative, got $amount"))
    z = meshpoints(domain)
    w = pdf.(Normal(Float64(supp.mean), Float64(supp.sd)), z)
    s = sum(w)
    add_vec = s > 0 ? (amount / s) .* w : fill(amount / length(n0), length(n0))
    return Float64.(n0) .+ add_vec
end

# ------------------------------------------------------------------------------
# EcologicalInterfaces.with_parameters
# ------------------------------------------------------------------------------

EcologicalInterfaces.with_parameters(prob::IPMProblem, ::Nothing) = prob

function EcologicalInterfaces.with_parameters(prob::IPMProblem, k::AbstractIPMKernel)
    return remake(prob; kernel=k)
end

function EcologicalInterfaces.with_parameters(prob::IPMProblem, K::AbstractMatrix)
    return remake(prob; kernel=MatrixKernel(Matrix{Float64}(K)))
end

function EcologicalInterfaces.with_parameters(prob::IPMProblem, θ::NamedTuple)
    isempty(θ) && return prob

    kern = prob.kernel
    n0 = prob.n0
    tspan = prob.tspan
    p = prob.p

    if haskey(θ, :kernel)
        kern = θ.kernel
    end
    if haskey(θ, :n0)
        n0 = collect(Float64, θ.n0)
    end
    if haskey(θ, :tspan)
        tspan = θ.tspan
    end

    has_mod = any(k -> haskey(θ, k), _IPM_KERNEL_MOD_KEYS)
    if has_mod && !(kern isa Function)
        kern = _apply_ipm_kernel_mod(kern, θ)
    end

    extra_keys = Tuple(k for k in keys(θ) if !(k in (:kernel, :n0, :tspan)))
    if !isempty(extra_keys)
        extra_nt = NamedTuple{extra_keys}(Tuple(getfield(θ, k) for k in extra_keys))
        p = _merge_ipm_params(p, extra_nt)
    end

    return remake(prob; kernel=kern, n0=n0, tspan=tspan, p=p)
end

# ------------------------------------------------------------------------------
# EcologicalInterfaces.apply_action
# ------------------------------------------------------------------------------

EcologicalInterfaces.apply_action(prob::IPMProblem, ::Nothing) = prob
function EcologicalInterfaces.apply_action(prob::IPMProblem,
                                           ::EcologicalInterfaces.NoIntervention)
    return prob
end

function EcologicalInterfaces.apply_action(prob::IPMProblem, f::Function)
    res = f(prob)
    if res isa IPMProblem
        return res
    elseif res isa AbstractIPMKernel
        return remake(prob; kernel=res)
    elseif res isa AbstractMatrix
        return remake(prob; kernel=MatrixKernel(Matrix{Float64}(res)))
    else
        throw(ArgumentError("action function must return an IPMProblem, AbstractIPMKernel, or AbstractMatrix; got $(typeof(res))"))
    end
end

function EcologicalInterfaces.apply_action(prob::IPMProblem, action::NamedTuple)
    isempty(action) && return prob

    kern = prob.kernel
    n0 = copy(float.(prob.n0))
    p = prob.p

    if haskey(action, :kernel)
        kern = action.kernel
    end

    has_mod = any(k -> haskey(action, k), _IPM_KERNEL_MOD_KEYS)
    if has_mod
        kern = _apply_ipm_kernel_mod(kern, action)
    end

    for skey in (:supplementation, :supplement, :release)
        if haskey(action, skey)
            n0 = _apply_ipm_supplementation(n0, prob.domain, getfield(action, skey))
        end
    end

    if haskey(action, :n0)
        n0 = collect(Float64, action.n0)
    end

    if haskey(action, :p)
        p_act = action.p
        p = p_act isa NamedTuple ? _merge_ipm_params(p, p_act) : p_act
    else
        handled = (_IPM_KERNEL_MOD_KEYS..., :kernel, :supplementation, :supplement,
                   :release, :n0, :p)
        extra_keys = Tuple(k for k in keys(action) if !(k in handled))
        if !isempty(extra_keys)
            extra_nt = NamedTuple{extra_keys}(Tuple(getfield(action, k) for k in extra_keys))
            p = _merge_ipm_params(p, extra_nt)
        end
    end

    return remake(prob; kernel=kern, n0=n0, p=p)
end

# ------------------------------------------------------------------------------
# EcologicalInterfaces.simulate
# ------------------------------------------------------------------------------

function EcologicalInterfaces.simulate(prob::IPMProblem;
                                       rng::AbstractRNG=Random.default_rng(),
                                       alg=DirectIteration(),
                                       kwargs...)
    return CommonSolve.solve(prob, alg; rng=rng, kwargs...)
end

# ------------------------------------------------------------------------------
# EcologicalInterfaces.outcome
# ------------------------------------------------------------------------------

function _ipm_mean_size(u_end::AbstractVector, domain)
    s = Float64(sum(u_end))
    if domain isa ContinuousDomain
        z = meshpoints(domain)
        if length(z) == length(u_end)
            return s > 0.0 ? Float64(dot(z, u_end)) / s : Float64(mean(z))
        end
    elseif domain isa ProductDomain
        pts = meshpoints(domain)
        if length(pts) == length(u_end)
            x1 = [pt[1] for pt in pts]
            return s > 0.0 ? Float64(dot(x1, u_end)) / s : Float64(mean(x1))
        end
    end
    n = length(u_end)
    return s > 0.0 ? sum(Float64(i) * Float64(u_end[i]) for i in 1:n) / s : 0.0
end

function _ipm_outcome(sol::IPMSolution, domain, threshold::Float64)
    totals = [Float64(sum(u)) for u in sol.u]
    initial_n = totals[1]
    final_n = totals[end]
    total_n = sum(totals)
    min_n = minimum(totals)
    n_steps = max(length(sol.t) - 1, 0)

    realized_gr = if n_steps > 0 && initial_n > 0.0
        final_n > 0.0 ? (final_n / initial_n)^(1.0 / n_steps) : 0.0
    else
        1.0
    end

    lam = if sol.eigenanalysis !== nothing && hasproperty(sol.eigenanalysis, :lambda) &&
             isfinite(sol.eigenanalysis.lambda)
        Float64(sol.eigenanalysis.lambda)
    else
        realized_gr
    end

    ms = _ipm_mean_size(sol.u[end], domain)
    q_extinct = any(n -> n < threshold, totals) ? 1.0 : 0.0

    return (;
            final_abundance=final_n,
            total_abundance=total_n,
            total_density=final_n,
            min_abundance=min_n,
            mean_size=ms,
            lambda=lam,
            growth_rate=realized_gr,
            quasi_extinct=q_extinct,)
end

function EcologicalInterfaces.outcome(sol::IPMSolution)
    return _ipm_outcome(sol, nothing, 1.0)
end

function EcologicalInterfaces.outcome(prob::IPMProblem, sol::IPMSolution)
    threshold = if prob.p isa NamedTuple && haskey(prob.p, :quasi_extinction_threshold)
        Float64(prob.p.quasi_extinction_threshold)
    elseif prob.p isa AbstractDict && haskey(prob.p, :quasi_extinction_threshold)
        Float64(prob.p[:quasi_extinction_threshold])
    else
        1.0
    end
    return _ipm_outcome(sol, prob.domain, threshold)
end

# ------------------------------------------------------------------------------
# EcologicalInterfaces.evaluate_resilience
# ------------------------------------------------------------------------------

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.AsymptoticResilience,
                                                  m::Union{IPMProblem,PeriodicIPM})
    return EcologicalInterfaces.evaluate_resilience(def, linearise(m))
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.AsymptoticResilience,
                                                  k::Union{AbstractIPMKernel,MegaKernel})
    return EcologicalInterfaces.evaluate_resilience(def, _ipm_projection_op(k))
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.TransientReactivity,
                                                  prob::IPMProblem)
    return EcologicalInterfaces.evaluate_resilience(def, linearise(prob))
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.TransientReactivity,
                                                  k::Union{AbstractIPMKernel,MegaKernel})
    return EcologicalInterfaces.evaluate_resilience(def, _ipm_projection_op(k))
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.TransientAttenuation,
                                                  prob::IPMProblem;
                                                  kwargs...)
    return EcologicalInterfaces.evaluate_resilience(def, linearise(prob); kwargs...)
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.TransientAttenuation,
                                                  k::Union{AbstractIPMKernel,MegaKernel};
                                                  kwargs...)
    return EcologicalInterfaces.evaluate_resilience(def, _ipm_projection_op(k); kwargs...)
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.TransientInertia,
                                                  prob::IPMProblem;
                                                  x0::Union{AbstractVector,Nothing}=nothing)
    v0 = def.mode == :case && x0 === nothing ? prob.n0 : x0
    return EcologicalInterfaces.evaluate_resilience(def, linearise(prob); x0=v0)
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.TransientInertia,
                                                  k::Union{AbstractIPMKernel,MegaKernel};
                                                  x0::Union{AbstractVector,Nothing}=nothing)
    return EcologicalInterfaces.evaluate_resilience(def, _ipm_projection_op(k); x0=x0)
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.PersistenceResilience,
                                                  prob::IPMProblem;
                                                  n_reps::Int=100,
                                                  initial_state::Union{Int,Nothing}=nothing,
                                                  rng::AbstractRNG=Random.default_rng())
    horizon_steps = max(1, round(Int, def.horizon))
    run_prob = remake(prob; tspan=(prob.tspan[1], prob.tspan[1] + horizon_steps))
    qe = quasi_extinction(run_prob; threshold=def.threshold, n_reps=n_reps,
                          initial_state=initial_state, rng=rng)
    return EcologicalInterfaces.ResilienceEstimate(1.0 - qe.prob_extinct,
                                                   def,
                                                   :persistence_probability;
                                                   horizon=Float64(horizon_steps),
                                                   metadata=(;
                                                             prob_extinct=qe.prob_extinct,
                                                             mean_time_to_extinction=qe.mean_time_to_extinction,
                                                             threshold=def.threshold,
                                                             n_reps=n_reps,))
end

# ------------------------------------------------------------------------------
# EcologicalInterfaces.effective_size
# ------------------------------------------------------------------------------

function EcologicalInterfaces.effective_size(def::EcologicalInterfaces.ProportionalEffectiveSize,
                                             k::Union{AbstractIPMKernel,MegaKernel};
                                             N::Real,
                                             scope::Symbol=:local,
                                             ploidy::Int=2)
    return _demographic_effective_size(def, N; scope=scope, ploidy=ploidy)
end

function EcologicalInterfaces.effective_size(def::EcologicalInterfaces.ProportionalEffectiveSize,
                                             prob::IPMProblem;
                                             N::Real=sum(prob.n0),
                                             scope::Symbol=:local,
                                             ploidy::Int=2)
    return _demographic_effective_size(def, N; scope=scope, ploidy=ploidy)
end

function EcologicalInterfaces.effective_size(def::Union{EcologicalInterfaces.VarianceEffectiveSize,
                                                        EcologicalInterfaces.InbreedingEffectiveSize,
                                                        EcologicalInterfaces.EigenvalueEffectiveSize},
                                             P::Union{AbstractIPMKernel,MegaKernel},
                                             F::Union{AbstractIPMKernel,MegaKernel};
                                             N::Real,
                                             repro_variance_ratio::Real=1.0,
                                             scope::Symbol=:local,
                                             ploidy::Int=2)
    return _demographic_effective_size(def, _ipm_matrix(P), _ipm_matrix(F), N;
                                       repro_variance_ratio=repro_variance_ratio,
                                       scope=scope, ploidy=ploidy)
end

function EcologicalInterfaces.effective_size(def::Union{EcologicalInterfaces.VarianceEffectiveSize,
                                                        EcologicalInterfaces.InbreedingEffectiveSize,
                                                        EcologicalInterfaces.EigenvalueEffectiveSize},
                                             k::ComposedKernel;
                                             N::Real,
                                             repro_variance_ratio::Real=1.0,
                                             scope::Symbol=:local,
                                             ploidy::Int=2)
    P, F = _survival_fecundity_matrices(k)
    return _demographic_effective_size(def, P, F, N;
                                       repro_variance_ratio=repro_variance_ratio,
                                       scope=scope, ploidy=ploidy)
end

function EcologicalInterfaces.effective_size(def::Union{EcologicalInterfaces.VarianceEffectiveSize,
                                                        EcologicalInterfaces.InbreedingEffectiveSize,
                                                        EcologicalInterfaces.EigenvalueEffectiveSize},
                                             prob::IPMProblem;
                                             N::Real=sum(prob.n0),
                                             repro_variance_ratio::Real=1.0,
                                             scope::Symbol=:local,
                                             ploidy::Int=2)
    P, F = _survival_fecundity_matrices(prob.kernel)
    return _demographic_effective_size(def, P, F, N;
                                       repro_variance_ratio=repro_variance_ratio,
                                       scope=scope, ploidy=ploidy)
end
