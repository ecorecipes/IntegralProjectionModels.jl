"""
    IPMSolution

Result of solving an IPMProblem.

# Fields
- `t`: time steps
- `u`: population state at each time (Vector of Vectors)
- `kernel_matrices`: materialized kernel(s)
- `eigenanalysis`: named tuple `(lambda, stable_dist, repro_value)` or `nothing`
- `retcode`: `:Success` or `:MaxIters`
- `lambdas`: per-step growth rates (for stochastic models)
"""
struct IPMSolution{T, U, K, E} <: AbstractProjectionSolution
    t::T
    u::U
    kernel_matrices::K
    eigenanalysis::E
    retcode::Symbol
    lambdas::Vector{Float64}
end

# --- Direct Iteration ---

"""
    solve(prob::IPMProblem, alg::DirectIteration; kwargs...)

Solve an IPM by iterating `n_{t+1} = K * n_t`.
"""
function CommonSolve.solve(
        prob::IPMProblem, alg::DirectIteration = DirectIteration();
        kwargs...
    )
    if _is_lagged_kernel(prob.kernel)
        return _solve_lagged_ipm(prob)
    end
    return _solve(prob.structure, prob.density, prob.stochasticity, prob, alg; kwargs...)
end

# Fallback: non-lagged kernels
_is_lagged_kernel(k) = false
# _is_lagged_kernel(::LaggedKernel) = true is defined in time_lag.jl

# Simple, density-independent, deterministic
function _solve(
        ::AbstractIPMStructure, ::DensityIndependent, ::Deterministic,
        prob::IPMProblem, ::DirectIteration; kwargs...
    )
    K = materialize(prob.kernel)
    t0, tf = prob.tspan
    n_steps = tf - t0

    u = Vector{typeof(prob.n0)}(undef, n_steps + 1)
    u[1] = copy(prob.n0)
    lambdas = Vector{Float64}(undef, n_steps)

    for t in 1:n_steps
        n_new = K * u[t]
        pop_t = sum(u[t])
        pop_new = sum(n_new)
        lambdas[t] = pop_t > 0 ? pop_new / pop_t : 0.0
        if prob.normalize && pop_new > 0
            n_new ./= pop_new
        end
        u[t + 1] = n_new
    end

    eigen_result = eigenanalysis_power(K)
    return IPMSolution(collect(t0:tf), u, K, eigen_result, :Success, lambdas)
end

# Density-dependent (deterministic or stochastic)
function _solve(
        ::AbstractIPMStructure, ::DensityDependent, ::Deterministic,
        prob::IPMProblem, ::DirectIteration; kwargs...
    )
    t0, tf = prob.tspan
    n_steps = tf - t0

    u = Vector{typeof(prob.n0)}(undef, n_steps + 1)
    u[1] = copy(prob.n0)
    lambdas = Vector{Float64}(undef, n_steps)
    kernel_matrices = Vector{AbstractMatrix}(undef, n_steps)

    for t in 1:n_steps
        # For DD models, kernel is a function of current pop state
        K = _build_dd_kernel(prob, u[t], t + t0 - 1)
        kernel_matrices[t] = K
        n_new = K * u[t]
        pop_t = sum(u[t])
        pop_new = sum(n_new)
        lambdas[t] = pop_t > 0 ? pop_new / pop_t : 0.0
        if prob.normalize && pop_new > 0
            n_new ./= pop_new
        end
        u[t + 1] = n_new
    end

    return IPMSolution(collect(t0:tf), u, kernel_matrices, nothing, :Success, lambdas)
end

# Stochastic kernel-resampled
function _solve(
        ::AbstractIPMStructure, ::Any, ::StochasticKernelResampled,
        prob::IPMProblem, ::DirectIteration;
        rng::AbstractRNG = Random.default_rng(),
        kernel_seq = nothing, initial_state::Union{Int, Nothing} = nothing, kwargs...
    )
    t0, tf = prob.tspan
    n_steps = tf - t0

    # prob.kernel should be a vector/tuple of kernels or a function returning indexed kernels
    kernel_set = prob.density isa DensityIndependent ?
        _build_kernel_set(prob, prob.n0, t0) : nothing
    n_kernels = length(kernel_set === nothing ? prob.kernel : kernel_set)

    if kernel_seq === nothing
        if prob.env_state isa MarkovEnvironment
            n_kernels == prob.env_state.n_environments ||
                throw(ArgumentError("Number of kernels ($n_kernels) must match env.n_environments ($(prob.env_state.n_environments))"))
            kernel_seq = simulate_environments(
                rng, prob.env_state, n_steps;
                initial_state = initial_state
            )
        else
            kernel_seq = rand(rng, 1:n_kernels, n_steps)
        end
    end

    u = Vector{typeof(prob.n0)}(undef, n_steps + 1)
    u[1] = copy(prob.n0)
    lambdas = Vector{Float64}(undef, n_steps)
    used_kernels = Vector{AbstractMatrix}(undef, n_steps)

    for t in 1:n_steps
        if prob.density isa DensityDependent
            kernel_set = _build_kernel_set(prob, u[t], t + t0 - 1)
        end
        K = kernel_set[kernel_seq[t]]
        used_kernels[t] = K
        n_new = K * u[t]
        pop_t = sum(u[t])
        pop_new = sum(n_new)
        lambdas[t] = pop_t > 0 ? pop_new / pop_t : 0.0
        if prob.normalize && pop_new > 0
            n_new ./= pop_new
        end
        u[t + 1] = n_new
    end

    return IPMSolution(collect(t0:tf), u, used_kernels, nothing, :Success, lambdas)
end

# Stochastic parameter-resampled
function _solve(
        ::AbstractIPMStructure, ::Any, ::StochasticParameterResampled,
        prob::IPMProblem, ::DirectIteration;
        rng::AbstractRNG = Random.default_rng(),
        initial_state::Union{Int, Nothing} = nothing, kwargs...
    )
    t0, tf = prob.tspan
    n_steps = tf - t0

    u = Vector{typeof(prob.n0)}(undef, n_steps + 1)
    u[1] = copy(prob.n0)
    lambdas = Vector{Float64}(undef, n_steps)
    kernel_matrices = Vector{AbstractMatrix}(undef, n_steps)

    env_seq = prob.env_state isa MarkovEnvironment ?
        simulate_environments(
            rng, prob.env_state, n_steps;
            initial_state = initial_state
        ) :
        nothing

    for t in 1:n_steps
        params = env_seq !== nothing ? env_seq[t] :
            _sample_env_state(prob, u[t], t + t0 - 1, rng)
        K = _build_param_kernel(prob, u[t], t + t0 - 1, params)
        kernel_matrices[t] = K
        n_new = K * u[t]
        pop_t = sum(u[t])
        pop_new = sum(n_new)
        lambdas[t] = pop_t > 0 ? pop_new / pop_t : 0.0
        if prob.normalize && pop_new > 0
            n_new ./= pop_new
        end
        u[t + 1] = n_new
    end

    return IPMSolution(collect(t0:tf), u, kernel_matrices, nothing, :Success, lambdas)
end

# --- Demographic stochasticity (finite-population integer counts on the mesh) ---

# Split a kernel into its survival-growth (sub-stochastic, Multinomial) and
# fecundity (rate, Poisson) discretized matrices. Requires PKernel/FKernel
# sub-kernels so the two can be sampled differently.
function _survival_fecundity_matrices(kernel)
    subs = kernel isa ComposedKernel ? kernel.subkernels : (kernel,)
    P = nothing
    F = nothing
    for sub in subs
        if sub isa PKernel
            M = Matrix{Float64}(materialize(sub))
            P = P === nothing ? M : P .+ M
        elseif sub isa FKernel
            M = Matrix{Float64}(materialize(sub))
            F = F === nothing ? M : F .+ M
        else
            error(
                "Demographic IPM solve requires PKernel (survival/growth) and " *
                    "FKernel (fecundity) sub-kernels so survival can be sampled as a " *
                    "Multinomial draw and fecundity as Poisson; got $(typeof(sub)). " *
                    "Build the kernel as PKernel(...) + FKernel(...)."
            )
        end
    end
    P === nothing && F === nothing && error("kernel has no sub-kernels to materialize")
    P === nothing && (P = zeros(size(F)))
    F === nothing && (F = zeros(size(P)))
    return P, F
end

function _solve(
        ::AbstractIPMStructure, ::DensityIndependent, ::Demographic,
        prob::IPMProblem, ::DirectIteration;
        rng::AbstractRNG = Random.default_rng(), kwargs...
    )
    P, F = _survival_fecundity_matrices(prob.kernel)
    for j in axes(P, 2)
        s = sum(@view P[:, j])
        s <= 1 + 1.0e-6 ||
            error(
            "Demographic IPM solve requires sub-stochastic survival-growth columns; " *
                "column $j of the P kernel sums to $s > 1. Check that survival ≤ 1 and that " *
                "the growth kernel is normalized (consider an eviction correction)."
        )
    end

    t0, tf = prob.tspan
    n_steps = tf - t0
    k = size(P, 1)

    u = Vector{Vector{Float64}}(undef, n_steps + 1)
    counts = round.(Int, prob.n0)
    u[1] = Float64.(counts)
    lambdas = Vector{Float64}(undef, n_steps)
    n_next = zeros(Int, k)

    for t in 1:n_steps
        prev = sum(counts)
        demographic_step!(rng, n_next, counts, P, F)
        counts = copy(n_next)
        newtot = sum(counts)
        lambdas[t] = prev > 0 ? newtot / prev : 0.0
        u[t + 1] = Float64.(counts)
    end

    return IPMSolution(collect(t0:tf), u, P .+ F, nothing, :Success, lambdas)
end

"""
    demographic_ensemble(prob::IPMProblem; n_reps=100, rng=Random.default_rng())

Run `n_reps` independent demographic-stochastic realizations of an IPM (binned on
the mesh) and return `(totals, sols)` where `totals` is an `(n_time × n_reps)`
matrix of total population sizes (consumable by `quasi_extinction`). If `prob` is
not already a `Demographic` problem it is `remake`d as one.
"""
function demographic_ensemble(
        prob::IPMProblem; n_reps::Int = 100,
        rng::AbstractRNG = Random.default_rng()
    )
    dprob = prob.stochasticity isa Demographic ? prob :
        remake(prob; stochasticity = Demographic())
    sols = [solve(dprob, DirectIteration(); rng = rng) for _ in 1:n_reps]
    n_time = length(sols[1].t)
    totals = Matrix{Float64}(undef, n_time, n_reps)
    for (r, s) in enumerate(sols)
        @inbounds for tt in 1:n_time
            totals[tt, r] = sum(s.u[tt])
        end
    end
    return totals, sols
end

# --- Eigen Analysis ---

function CommonSolve.solve(prob::IPMProblem, alg::EigenAnalysis; kwargs...)
    if _is_lagged_kernel(prob.kernel)
        return _solve_lagged_ipm_eigen(prob)
    end
    K = materialize(prob.kernel)
    ea = eigenanalysis_full(K)
    u = [copy(prob.n0)]
    return IPMSolution([prob.tspan[1]], u, K, ea, :Success, Float64[])
end

# --- Helper functions ---

function _build_dd_kernel(prob::IPMProblem, n_t, t)
    # prob.kernel should be a function: (n_t, t, p) -> AbstractIPMKernel
    kernel = prob.kernel(n_t, t, prob.p)
    return materialize(kernel)
end

function _build_kernel_set(prob::IPMProblem, n_t, t)
    if prob.kernel isa AbstractVector || prob.kernel isa Tuple
        return [_materialize_kernel_entry(prob, k, n_t, t) for k in prob.kernel]
    end
    return prob.kernel
end

function _build_param_kernel(prob::IPMProblem, n_t, t, params)
    kernel = prob.density isa DensityDependent ?
        prob.kernel(n_t, t, params) :
        prob.kernel(params)
    return materialize(kernel)
end

function _materialize_kernel_entry(prob::IPMProblem, kernel, n_t, t)
    if prob.density isa DensityDependent && kernel isa Function
        return materialize(kernel(n_t, t, prob.p))
    end
    return materialize(kernel)
end

function _sample_env_state(prob::IPMProblem, n_t, t, rng::AbstractRNG = Random.default_rng())
    applicable(prob.env_state, rng, n_t, t) && return prob.env_state(rng, n_t, t)
    applicable(prob.env_state, n_t, t) && return prob.env_state(n_t, t)
    return prob.env_state(t)
end

# --- High-level project / stoch_lambda / quasi_extinction dispatches ---

function StructuredPopulationCore.project(
        prob::IPMProblem;
        rng::AbstractRNG = Random.default_rng(), kwargs...
    )
    return CommonSolve.solve(prob, DirectIteration(); rng = rng, kwargs...)
end

function StructuredPopulationCore.project(
        k::Union{AbstractIPMKernel, MegaKernel},
        n0::AbstractVector, n_steps::Int;
        normalize::Bool = false
    )
    return project(Matrix{Float64}(materialize(k)), n0, n_steps; normalize = normalize)
end

function StructuredPopulationCore.project(
        kernels::AbstractVector{
            <:Union{
                AbstractIPMKernel,
                MegaKernel,
            },
        },
        env::MarkovEnvironment, n0::AbstractVector,
        tspan::Int;
        n_reps::Int = 1,
        initial_state::Union{Int, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng()
    )
    mats = [Matrix{Float64}(materialize(k)) for k in kernels]
    return project_markov(
        rng, mats, env, n0, tspan;
        n_reps = n_reps, initial_state = initial_state
    )
end

function StructuredPopulationCore.stochastic_growth_rate(
        kernels::AbstractVector{
            <:Union{
                AbstractIPMKernel,
                MegaKernel,
            },
        };
        n_steps::Int = 10000,
        burn_in::Int = 1000,
        rng::AbstractRNG = Random.default_rng()
    )
    mats = [Matrix{Float64}(materialize(k)) for k in kernels]
    return stochastic_growth_rate(mats; n_steps = n_steps, burn_in = burn_in, rng = rng)
end

function StructuredPopulationCore.stochastic_growth_rate(
        kernels::AbstractVector{
            <:Union{
                AbstractIPMKernel,
                MegaKernel,
            },
        },
        env::MarkovEnvironment;
        n_steps::Int = 10000,
        burn_in::Int = 1000,
        initial_state::Union{Int, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng()
    )
    mats = [Matrix{Float64}(materialize(k)) for k in kernels]
    return stochastic_growth_rate(
        mats, env; n_steps = n_steps, burn_in = burn_in,
        initial_state = initial_state, rng = rng
    )
end

function StructuredPopulationCore.stochastic_growth_rate(
        prob::IPMProblem;
        n_steps::Union{Int, Nothing} = nothing,
        burn_in::Union{Int, Nothing} = nothing,
        initial_state::Union{Int, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng()
    )
    if prob.stochasticity isa StochasticKernelResampled &&
            prob.density isa DensityIndependent
        mats = [Matrix{Float64}(M) for M in _build_kernel_set(prob, prob.n0, prob.tspan[1])]
        steps = something(n_steps, max(prob.tspan[2] - prob.tspan[1], 1000))
        b_in = something(burn_in, div(steps, 10))
        if prob.env_state isa MarkovEnvironment
            return stochastic_growth_rate(
                mats, prob.env_state;
                n_steps = steps, burn_in = b_in,
                initial_state = initial_state, rng = rng
            )
        end
        return stochastic_growth_rate(mats; n_steps = steps, burn_in = b_in, rng = rng)
    end
    run_prob = n_steps === nothing ? prob :
        remake(prob; tspan = (prob.tspan[1], prob.tspan[1] + n_steps))
    sol = solve(run_prob, DirectIteration(); rng = rng, initial_state = initial_state)
    b_in = something(burn_in, div(length(sol.lambdas), 10))
    return stochastic_growth_rate(sol; burn_in = b_in)
end

function _is_pgf_decomposable_kernel(kernel)
    if kernel isa PKernel || kernel isa FKernel
        return true
    elseif kernel isa ComposedKernel
        return !isempty(kernel.subkernels) &&
            all(sub -> sub isa PKernel || sub isa FKernel, kernel.subkernels)
    else
        return false
    end
end

function _pgf_survival_fecundity_matrices(kernel)
    subs = if kernel isa ComposedKernel
        kernel.subkernels
    elseif kernel isa PKernel || kernel isa FKernel
        (kernel,)
    else
        throw(
            ArgumentError(
                "quasi_extinction with method = :pgf requires PKernel (survival/growth) and/or " *
                    "FKernel (fecundity) sub-kernels; got $(typeof(kernel))"
            )
        )
    end
    isempty(subs) &&
        throw(ArgumentError("kernel has no sub-kernels to materialize"))
    P = nothing
    F = nothing
    for sub in subs
        if sub isa PKernel
            M = Matrix{Float64}(materialize(sub))
            P = P === nothing ? M : P .+ M
        elseif sub isa FKernel
            M = Matrix{Float64}(materialize(sub))
            F = F === nothing ? M : F .+ M
        else
            throw(
                ArgumentError(
                    "quasi_extinction with method = :pgf requires PKernel (survival/growth) " *
                        "and/or FKernel (fecundity) sub-kernels; got $(typeof(sub))"
                )
            )
        end
    end
    if P === nothing && F === nothing
        throw(ArgumentError("kernel has no PKernel or FKernel sub-kernels to materialize"))
    elseif P === nothing
        Fmat = F
        Pmat = zeros(Float64, size(Fmat))
        return Pmat, Fmat
    elseif F === nothing
        Pmat = P
        Fmat = zeros(Float64, size(Pmat))
        return Pmat, Fmat
    else
        return P, F
    end
end

function _validate_pgf_counts(n0::AbstractVector, S::Int)
    length(n0) == S ||
        throw(DimensionMismatch("n0 length ($(length(n0))) must match discretised kernel dimension ($S)"))
    counts = Vector{Float64}(undef, S)
    @inbounds for i in 1:S
        v = Float64(n0[i])
        isfinite(v) || throw(ArgumentError("n0[$i] must be finite, got $(n0[i])"))
        v >= 0.0 || throw(ArgumentError("n0[$i] must be non-negative, got $(n0[i])"))
        counts[i] = round(v)
    end
    return counts
end

function _pgf_quasi_extinction_result(curve::Vector{Float64}, threshold::Float64)
    prob_extinct = curve[end]
    H = length(curve) - 1
    mean_ext_time = if prob_extinct <= 0.0
        NaN
    else
        num = 0.0
        @inbounds for τ in 1:H
            dq = curve[τ + 1] - curve[τ]
            if dq > 0.0
                num += Float64(τ) * dq
            end
        end
        num / prob_extinct
    end
    return QuasiExtinctionResult{Float64}(
        threshold, prob_extinct, mean_ext_time, Float64[], curve
    )
end

function _can_use_pgf(prob::IPMProblem, threshold::Real)
    prob.density isa DensityIndependent || return false
    prob.stochasticity isa Demographic || return false
    prob.normalize && return false
    prob.env_state === nothing || return false
    _is_pgf_decomposable_kernel(prob.kernel) || return false
    thr = Float64(threshold)
    (isfinite(thr) && 0.0 < thr <= 1.0) || return false
    prob.tspan[2] >= prob.tspan[1] || return false
    return true
end

function _quasi_extinction_pgf(
        prob::IPMProblem;
        threshold::Real = 1.0,
        kernel_seq::Union{Nothing, AbstractVector{<:Integer}} = nothing
    )
    prob.density isa DensityIndependent || throw(
        ArgumentError(
            "quasi_extinction with method = :pgf requires a DensityIndependent IPMProblem; " *
                "got $(typeof(prob.density))"
        )
    )
    prob.stochasticity isa Demographic || throw(
        ArgumentError(
            "quasi_extinction with method = :pgf requires a Demographic IPMProblem " *
                "(Multinomial survival + Poisson fecundity); got $(typeof(prob.stochasticity))"
        )
    )
    prob.normalize && throw(
        ArgumentError(
            "quasi_extinction with method = :pgf does not support normalized projections (`normalize = true`)"
        )
    )
    thr = Float64(threshold)
    (isfinite(thr) && 0.0 < thr <= 1.0) || throw(
        ArgumentError(
            "quasi_extinction with method = :pgf computes exact absorbing extinction (N == 0), " *
                "which under strict `< threshold` on integer counts requires 0 < threshold <= 1; " *
                "got threshold = $threshold. Use method = :mc for non-absorbing thresholds."
        )
    )
    horizon = prob.tspan[2] - prob.tspan[1]
    horizon >= 0 || throw(
        ArgumentError(
            "tspan end ($(prob.tspan[2])) must be >= tspan start ($(prob.tspan[1]))"
        )
    )

    k = prob.kernel
    if k isa Union{PKernel, FKernel, ComposedKernel}
        prob.env_state === nothing || throw(
            ArgumentError(
                "quasi_extinction with method = :pgf on a single IPM kernel does not " *
                    "support an attached env_state of type $(typeof(prob.env_state))"
            )
        )
        kernel_seq === nothing || throw(
            ArgumentError(
                "kernel_seq is only supported when prob.kernel is a collection of IPM kernels"
            )
        )
        Pmat, Fmat = _pgf_survival_fecundity_matrices(k)
        S = size(Pmat, 1)
        counts = _validate_pgf_counts(prob.n0, S)
        curve = StructuredPopulationCore.extinction_pgf(Pmat, Fmat, counts, horizon)
        return _pgf_quasi_extinction_result(curve, thr)
    elseif k isa AbstractVector || k isa Tuple
        isempty(k) && throw(ArgumentError("prob.kernel collection must not be empty"))
        kernel_seq !== nothing || throw(
            ArgumentError(
                "quasi_extinction with method = :pgf on a collection of IPM kernels " *
                    "requires an explicit deterministic `kernel_seq` of length $horizon; " *
                    "unconditional environmental stochasticity is not supported by single-sequence PGF"
            )
        )
        length(kernel_seq) == horizon || throw(
            DimensionMismatch(
                "kernel_seq length ($(length(kernel_seq))) must match horizon ($horizon)"
            )
        )
        n_models = length(k)
        P_pool = Vector{Matrix{Float64}}(undef, n_models)
        F_pool = Vector{Matrix{Float64}}(undef, n_models)
        for (idx, ki) in enumerate(k)
            P_pool[idx], F_pool[idx] = _pgf_survival_fecundity_matrices(ki)
        end
        S = size(P_pool[1], 1)
        counts = _validate_pgf_counts(prob.n0, S)
        Ps = Vector{Matrix{Float64}}(undef, horizon)
        Fs = Vector{Matrix{Float64}}(undef, horizon)
        @inbounds for t in 1:horizon
            idx = Int(kernel_seq[t])
            1 <= idx <= n_models || throw(
                ArgumentError(
                    "kernel_seq[$t] = $idx is out of bounds for $n_models kernels"
                )
            )
            Ps[t] = P_pool[idx]
            Fs[t] = F_pool[idx]
        end
        curve = StructuredPopulationCore.extinction_pgf(Ps, Fs, counts)
        return _pgf_quasi_extinction_result(curve, thr)
    else
        throw(
            ArgumentError(
                "quasi_extinction with method = :pgf requires `prob.kernel` to be composed of " *
                    "PKernel and/or FKernel sub-kernels (or a collection of such kernels with " *
                    "`kernel_seq`); got $(typeof(k))"
            )
        )
    end
end

"""
    quasi_extinction(prob::IPMProblem; threshold = 1.0, n_reps = 100,
                     initial_state = nothing, rng = Random.default_rng(),
                     method = :mc, kernel_seq = nothing) -> QuasiExtinctionResult

Compute quasi-extinction risk for an [`IPMProblem`](@ref) over elapsed times `0:H`
(`H = prob.tspan[2] - prob.tspan[1]`) under the strict `< threshold` crossing convention.

# Methods
- `method = :mc` (default): Estimate quasi-extinction risk from `n_reps` Monte Carlo
  realizations using `rng`.
- `method = :pgf`: Compute the exact absorbing extinction probability curve
  ``q(\\tau) = \\mathbb{P}(N_\\tau = \\mathbf{0})`` for ``\\tau = 0, \\dots, H`` on the
  discretised mesh via the multitype Galton–Watson backward PGF recursion
  (`StructuredPopulationCore.extinction_pgf`), matching the binned `demographic_step!`
  survival (`PKernel`) and fecundity (`FKernel`) matrices (including mesh scaling `h` /
  cell measures) with zero Monte Carlo variance and exact conditional mean time to
  extinction. Strictly requires a `DensityIndependent`, `Demographic` problem with
  `PKernel` / `FKernel` sub-kernels and an absorbing threshold `0 < threshold <= 1` (so
  integer `N < threshold` iff `N == 0`). For a collection of decomposable kernels, pass an
  explicit deterministic `kernel_seq` of length `H` to compute exact extinction conditional
  on that sequence. Throws an `ArgumentError` or `DimensionMismatch` whenever preconditions
  are not met (never falls back to `:mc`).
"""
function StructuredPopulationCore.quasi_extinction(
        prob::IPMProblem;
        threshold::Real = 1.0,
        n_reps::Int = 100,
        initial_state::Union{Int, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng(),
        method::Symbol = :mc,
        kernel_seq::Union{Nothing, AbstractVector{<:Integer}} = nothing
    )
    if method === :pgf
        return _quasi_extinction_pgf(prob; threshold = threshold, kernel_seq = kernel_seq)
    elseif method !== :mc
        throw(ArgumentError("method must be :mc or :pgf; got :$method"))
    end
    n_reps >= 1 || throw(ArgumentError("n_reps must be positive, got $n_reps"))
    if prob.stochasticity isa Demographic
        totals, _ = demographic_ensemble(prob; n_reps = n_reps, rng = rng)
        return quasi_extinction(totals; threshold = threshold)
    elseif prob.stochasticity isa StochasticKernelResampled &&
            prob.density isa DensityIndependent &&
            prob.env_state isa MarkovEnvironment
        mats = [Matrix{Float64}(M) for M in _build_kernel_set(prob, prob.n0, prob.tspan[1])]
        tspan = prob.tspan[2] - prob.tspan[1]
        res = project_markov(
            rng, mats, prob.env_state, prob.n0, tspan;
            n_reps = n_reps, initial_state = initial_state
        )
        return quasi_extinction(res.trajectories; threshold = threshold)
    end
    sols = [
        solve(prob, DirectIteration(); rng = rng, initial_state = initial_state)
            for _ in 1:n_reps
    ]
    return quasi_extinction(sols; threshold = threshold)
end

function StructuredPopulationCore.quasi_extinction(
        kernels::AbstractVector{
            <:Union{
                AbstractIPMKernel,
                MegaKernel,
            },
        },
        env::MarkovEnvironment,
        n0::AbstractVector, tspan::Int;
        threshold::Real = 1.0, n_reps::Int = 100,
        initial_state::Union{Int, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng()
    )
    mats = [Matrix{Float64}(materialize(k)) for k in kernels]
    return quasi_extinction(
        mats, env, n0, tspan;
        threshold = threshold, n_reps = n_reps,
        initial_state = initial_state, rng = rng
    )
end

# Continuous-time solve methods are provided by ContinuousStatePopulationDynamics
# on the shared CommonSolve.solve generic. IntegralProjectionModels re-exports
# those types during the compatibility phase without redefining the methods.
