"""
Kernel materialization: discretize continuous kernels into matrices using the midpoint rule.

For a kernel K(z', z) on domain [L, U] with n meshpoints:
- Bin edges: linspace(L, U, n+1)
- Midpoints: z[i] = (edges[i] + edges[i+1]) / 2
- Step size: h = (U - L) / n
- Matrix entry: M[i,j] = h * K(z[i], z[j])
"""

"""
    materialize(k::PKernel) -> Matrix

Discretize a survival-growth kernel using the midpoint rule:
`M[i,j] = h * survival(z[j]) * growth(z[i], z[j])`.

Eviction corrections (`TruncatedDistributions`, `DiscreteExtrema`) are applied
strictly to the **growth probability distribution** before multiplying by
survival `s(z[j])`, so column sums equal `s(z[j])` and mortality is never erased.
"""
function materialize(k::PKernel)
    z = meshpoints(k.domain)
    h = step_size(k.domain)
    m = length(z)
    T = typeof(h * k.survival(z[1]) * k.growth(z[1], z[1]))
    K = zeros(T, m, m)

    if k.eviction == TruncatedDistributions
        for j in 1:m
            s_j = k.survival(z[j])
            for i in 1:m
                g_ij = truncated_growth(k.growth, z[i], z[j], k.domain)
                K[i, j] = s_j * g_ij * h
            end
        end
    elseif k.eviction == DiscreteExtrema
        # Build growth probability density matrix G FIRST, apply discrete extrema
        # correction to G (NOT survival-weighted P), then scale each column by s(z[j]).
        G = zeros(T, m, m)
        for j in 1:m
            for i in 1:m
                G[i, j] = k.growth(z[i], z[j]) * h
            end
            tails = growth_tails(k.growth, z[j], k.domain)
            if tails !== nothing
                lower_tail, upper_tail = tails
                G[1, j] += lower_tail
                G[m, j] += upper_tail
            end
        end

        if growth_tails(k.growth, z[1], k.domain) === nothing
            # Fallback for custom growth rates without an analytical CDF:
            # correct column deficits on the unit-sum growth matrix G before survival.
            mid = m ÷ 2
            for j in 1:m
                col_sum = sum(view(G, :, j))
                if col_sum > 0 && col_sum < one(col_sum)
                    deficit = one(col_sum) - col_sum
                    if j <= mid
                        G[1, j] += deficit
                    else
                        G[m, j] += deficit
                    end
                end
            end
        end

        for j in 1:m
            s_j = k.survival(z[j])
            for i in 1:m
                K[i, j] = s_j * G[i, j]
            end
        end
    else
        for j in 1:m
            s_j = k.survival(z[j])
            for i in 1:m
                K[i, j] = s_j * k.growth(z[i], z[j]) * h
            end
        end
    end

    return K
end

# Helper to decompose structured fecundity vital rates into
# (expected_offspring(z), recruit_mean, recruit_sd) for eviction correction.
function _fecundity_components(f::FecundityRate, z)
    expected = f.establishment_prob * exp(f.intercept + f.slope * z)
    return (expected, f.recruit_mean, f.recruit_sd)
end

function _fecundity_components(f::LogisticFecundityRate, z)
    expected = logistic(f.repr_int + f.repr_slope * z) * exp(f.seed_int + f.seed_slope * z)
    return (expected, f.recruit_mean, f.recruit_sd)
end

function _fecundity_components(r::RecruitmentDistribution, z)
    return (one(r.mean), r.mean, r.sd)
end

_fecundity_components(::Any, z) = nothing

"""
    materialize(k::FKernel) -> Matrix

Discretize a fecundity kernel using the midpoint rule:
`M[i,j] = h * fecundity(z[i], z[j])`.

For structured fecundity rates (`FecundityRate`, `LogisticFecundityRate`,
`RecruitmentDistribution`), `TruncatedDistributions` normalizes the recruit size
density via [`truncated_recruit`](@ref) and `DiscreteExtrema` assigns lower/upper
recruit size tails to bins `1` and `m`, preserving total expected offspring per
parent size. Unstructured custom fecundity rates are left unrenormalized.
"""
function materialize(k::FKernel)
    z = meshpoints(k.domain)
    h = step_size(k.domain)
    m = length(z)
    T = typeof(h * k.fecundity(z[1], z[1]))
    K = zeros(T, m, m)

    decomp_test = _fecundity_components(k.fecundity, z[1])

    if k.eviction == TruncatedDistributions && decomp_test !== nothing
        for j in 1:m
            expected_j, r_mean, r_sd = _fecundity_components(k.fecundity, z[j])
            for i in 1:m
                K[i, j] = expected_j * truncated_recruit(r_mean, r_sd, z[i], k.domain) * h
            end
        end
    elseif k.eviction == DiscreteExtrema && decomp_test !== nothing
        # Build corrected recruit size density (integrating to 1) first, then scale by expected offspring
        _, r_mean, r_sd = decomp_test
        d = Normal(r_mean, r_sd)
        lower_tail, upper_tail = recruit_tails(r_mean, r_sd, k.domain)
        r_vec = Vector{T}(undef, m)
        for i in 1:m
            r_vec[i] = pdf(d, z[i]) * h
        end
        r_vec[1] += lower_tail
        r_vec[m] += upper_tail
        for j in 1:m
            expected_j, _, _ = _fecundity_components(k.fecundity, z[j])
            for i in 1:m
                K[i, j] = expected_j * r_vec[i]
            end
        end
    else
        for j in 1:m
            for i in 1:m
                K[i, j] = k.fecundity(z[i], z[j]) * h
            end
        end
    end

    return K
end

"""
    materialize(k::CustomKernel) -> Matrix

Discretize a custom kernel. The function is called as `func(z', z)`.
"""
function materialize(k::CustomKernel)
    z = meshpoints(k.domain)
    h = step_size(k.domain)
    m = length(z)
    T = typeof(h * k.func(z[1], z[1]))
    K = zeros(T, m, m)

    for j in 1:m
        for i in 1:m
            K[i, j] = k.func(z[i], z[j]) * h
        end
    end

    return K
end

"""
    materialize(k::ComposedKernel) -> Matrix

Materialize a composed kernel by summing the materialized sub-kernels.
"""
function materialize(k::ComposedKernel)
    first_matrix = materialize(first(k.subkernels))
    K = copy(first_matrix)
    for subkernel in Base.Iterators.drop(k.subkernels, 1)
        K .+= materialize(subkernel)
    end
    return K
end

"""
    materialize(k::MatrixKernel) -> Matrix

Return the stored matrix directly.
"""
materialize(k::MatrixKernel) = k.matrix
materialize(K::AbstractMatrix) = K

# --- Multi-dimensional (ProductDomain) & separable (ProductKernel) materialization ---

@inline function _eval_state_fn(f, z::Tuple)
    applicable(f, z) && return f(z)
    return f(z...)
end

@inline function _eval_pair_fn(f, zp::Tuple, z::Tuple)
    applicable(f, zp, z) && return f(zp, z)
    return f(zp..., z...)
end

function materialize(k::PKernel{<:Any, <:Any, <:ProductDomain})
    pts = meshpoints(k.domain)
    w = meshweights(k.domain)
    m = length(pts)
    T = typeof(
        w[1] * _eval_state_fn(k.survival, pts[1]) *
            _eval_pair_fn(k.growth, pts[1], pts[1])
    )
    K = zeros(T, m, m)

    if k.eviction == TruncatedDistributions
        G = zeros(T, m, m)
        for j in 1:m
            zj = pts[j]
            col_sum = zero(T)
            for i in 1:m
                gij = _eval_pair_fn(k.growth, pts[i], zj) * w[i]
                G[i, j] = gij
                col_sum += gij
            end
            s_j = _eval_state_fn(k.survival, zj)
            scale = col_sum > zero(T) ? s_j / col_sum : zero(T)
            for i in 1:m
                K[i, j] = G[i, j] * scale
            end
        end
    else
        for j in 1:m
            zj = pts[j]
            s_j = _eval_state_fn(k.survival, zj)
            for i in 1:m
                K[i, j] = s_j * _eval_pair_fn(k.growth, pts[i], zj) * w[i]
            end
        end
    end

    return K
end

function materialize(k::FKernel{<:Any, <:ProductDomain})
    pts = meshpoints(k.domain)
    w = meshweights(k.domain)
    m = length(pts)
    T = typeof(w[1] * _eval_pair_fn(k.fecundity, pts[1], pts[1]))
    K = zeros(T, m, m)
    for j in 1:m
        zj = pts[j]
        for i in 1:m
            K[i, j] = _eval_pair_fn(k.fecundity, pts[i], zj) * w[i]
        end
    end
    return K
end

function materialize(k::CustomKernel{<:Any, <:ProductDomain})
    pts = meshpoints(k.domain)
    w = meshweights(k.domain)
    m = length(pts)
    T = typeof(w[1] * _eval_pair_fn(k.func, pts[1], pts[1]))
    K = zeros(T, m, m)
    for j in 1:m
        zj = pts[j]
        for i in 1:m
            K[i, j] = _eval_pair_fn(k.func, pts[i], zj) * w[i]
        end
    end
    return K
end

"""
    materialize(pk::ProductKernel) -> Matrix

Discretise a separable multi-dimensional [`ProductKernel`](@ref) via Kronecker
products in column-major axis order (`kron(M2, M1)` in 2D).
"""
function materialize(pk::ProductKernel)
    mats = map(materialize, pk.kernels)
    return foldl((acc, M) -> kron(M, acc), Base.Iterators.drop(mats, 1); init = first(mats))
end

"""
    materialize(mk::MegaKernel) -> Matrix

Materialize a mega-kernel into a block matrix for general models.

State ordering follows the order of `states`. Each continuous state
contributes `n_meshpoints` rows/columns; each discrete state contributes
`n_states` rows/columns.
"""
function materialize(mk::MegaKernel)
    state_names = keys(mk.states)
    state_sizes = [n_states(mk.states[s]) for s in state_names]
    total = sum(state_sizes)

    # Compute offsets for each state
    offsets = Dict{Symbol, Int}()
    offset = 0
    for (name, sz) in zip(state_names, state_sizes)
        offsets[name] = offset
        offset += sz
    end

    materialized = Dict{Tuple{Symbol, Symbol}, AbstractMatrix}()
    for (key, kernel) in mk.kernels
        materialized[key] = materialize(kernel)
    end

    # Infer element type from sub-kernels
    Telm = isempty(materialized) ? Float64 :
        promote_type((eltype(M) for M in values(materialized))...)
    K = zeros(Telm, total, total)

    for ((from, to), M) in materialized
        r_start = offsets[to] + 1
        r_end = offsets[to] + n_states(mk.states[to])
        c_start = offsets[from] + 1
        c_end = offsets[from] + n_states(mk.states[from])
        K[r_start:r_end, c_start:c_end] .= M
    end

    return K
end
