"""
Eviction correction methods for IPM kernels.

Eviction occurs when individuals are "lost" outside domain bounds because
growth transitions produce sizes beyond the modeled range. Correction
ensures column sums of the discretized kernel are preserved.
"""

"""
    EvictionCorrection

Enum specifying the type of eviction correction to apply.
- `NoCorrection`: no adjustment
- `TruncatedDistributions`: divide growth density by CDF within bounds
- `DiscreteExtrema`: redistribute lost mass to domain boundaries
"""
@enum EvictionCorrection begin
    NoCorrection
    TruncatedDistributions
    DiscreteExtrema
end

"""
    truncated_growth(g::AbstractGrowthRate, z_prime, z, domain::ContinuousDomain)

Evaluate growth kernel with truncated distribution correction.
Divides the density by the probability mass within the domain bounds,
ensuring the growth distribution integrates to 1 over the domain.
"""
function truncated_growth(g::NormalGrowth, z_prime, z, domain::ContinuousDomain)
    mu = g.intercept + g.slope * z
    d = Normal(mu, g.sigma)
    raw = pdf(d, z_prime)
    correction = cdf(d, domain.upper) - cdf(d, domain.lower)
    return correction > 0 ? raw / correction : raw
end

function truncated_growth(g::LogNormalGrowth, z_prime, z, domain::ContinuousDomain)
    mu = g.intercept + g.slope * z
    d = LogNormal(mu, g.sigma)
    raw = pdf(d, z_prime)
    correction = cdf(d, domain.upper) - cdf(d, domain.lower)
    return correction > 0 ? raw / correction : raw
end

function truncated_growth(g, z_prime, z, domain::ContinuousDomain)
    return g(z_prime, z)
end

"""
    truncated_recruit(r, z_prime, domain::ContinuousDomain)

Apply truncation correction to a recruitment/offspring size distribution.
"""
function truncated_recruit(recruit_mean, recruit_sd, z_prime, domain::ContinuousDomain)
    d = Normal(recruit_mean, recruit_sd)
    raw = pdf(d, z_prime)
    correction = cdf(d, domain.upper) - cdf(d, domain.lower)
    return correction > 0 ? raw / correction : raw
end

"""
    growth_tails(g::AbstractGrowthRate, z, domain::ContinuousDomain) -> (lower, upper)

Return the probability mass evicted below `domain.lower` and above `domain.upper`
for the growth distribution conditioned on parent size `z`, or `nothing` if the
growth rate does not have an analytical CDF.
"""
function growth_tails(g::NormalGrowth, z, domain::ContinuousDomain)
    mu = g.intercept + g.slope * z
    d = Normal(mu, g.sigma)
    lower = cdf(d, domain.lower)
    upper = ccdf(d, domain.upper)
    return (lower, upper)
end

function growth_tails(g::LogNormalGrowth, z, domain::ContinuousDomain)
    mu = g.intercept + g.slope * z
    d = LogNormal(mu, g.sigma)
    lower = cdf(d, domain.lower)
    upper = ccdf(d, domain.upper)
    return (lower, upper)
end

growth_tails(::Any, z, ::ContinuousDomain) = nothing

"""
    recruit_tails(recruit_mean, recruit_sd, domain::ContinuousDomain) -> (lower, upper)

Return the lower-tail (`< domain.lower`) and upper-tail (`> domain.upper`) evicted
probability masses of a `Normal(recruit_mean, recruit_sd)` offspring size distribution.
"""
function recruit_tails(recruit_mean, recruit_sd, domain::ContinuousDomain)
    d = Normal(recruit_mean, recruit_sd)
    return (cdf(d, domain.lower), ccdf(d, domain.upper))
end

"""
    apply_discrete_extrema!(G::AbstractMatrix)

Discrete extrema eviction correction on a **normalized transition/growth
probability matrix `G`** (BEFORE multiplying by survival): redistributes any
deficit `1 - sum(G[:, j])` to the nearest boundary bin (`1` for columns in the
first half, `m` for columns in the second half).

Do not call directly on a survival-weighted `PKernel` matrix (doing so would
treat mortality `1 - s(z)` as eviction). `materialize(::PKernel)` applies
eviction correction to the growth distribution before multiplying by survival.
"""
function apply_discrete_extrema!(K::AbstractMatrix)
    m = size(K, 1)
    mid = m ÷ 2
    for j in axes(K, 2)
        col_sum = sum(view(K, :, j))
        if col_sum > 0
            deficit = one(col_sum) - col_sum
            if j <= mid
                K[1, j] += deficit
            else
                K[m, j] += deficit
            end
        end
    end
    return K
end
