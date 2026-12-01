"""
Utility functions for IPM construction and analysis.
"""

"""
    rate_to_proportion(rate)

Convert a rate (potentially > 1) to a proportion (0, 1) via `1 - exp(-rate)`.
"""
rate_to_proportion(rate) = 1 - exp(-rate)

"""
    proportion_to_rate(prop)

Convert a proportion (0, 1) to a rate via `-log(1 - prop)`.
"""
proportion_to_rate(prop) = -log(1 - prop)

"""
    uniform_population(domain::AbstractStateDomain)

Create a uniform initial population vector with total mass 1 on a 1D
`ContinuousDomain` or multi-dimensional `ProductDomain`.
"""
function uniform_population(domain::ContinuousDomain)
    n = n_states(domain)
    return fill(1.0 / n, n)
end

function uniform_population(domain::ProductDomain)
    n = n_states(domain)
    return fill(1.0 / n, n)
end

"""
    point_population(domain::ContinuousDomain, z0::Real)
    point_population(domain::ProductDomain{N}, z0)

Create an initial population concentrated at state `z0` (scalar for 1D, or an
`N`-tuple / length-`N` vector for an `N`-dimensional `ProductDomain`).
"""
function point_population(domain::ContinuousDomain, z0::Real)
    z = meshpoints(domain)
    idx = argmin(abs.(z .- z0))
    n = zeros(n_states(domain))
    n[idx] = 1.0
    return n
end

function point_population(domain::ProductDomain{N},
                          z0::Union{NTuple{N,Real},AbstractVector{<:Real}}) where {N}
    length(z0) == N ||
        throw(DimensionMismatch("point z0 length ($(length(z0))) must match ndims(domain) ($N)"))
    pts = meshpoints(domain)
    z0f = NTuple{N,Float64}(Float64(z0[k]) for k in 1:N)
    idx = argmin([sum((pt[k] - z0f[k])^2 for k in 1:N) for pt in pts])
    n = zeros(Float64, n_states(domain))
    n[idx] = 1.0
    return n
end

"""
    normal_population(domain::ContinuousDomain, mean, sd)
    normal_population(domain::ProductDomain{N}, means, sds)
    normal_population(domain::ProductDomain{N}, dist::MultivariateDistribution)

Create a normalised initial population following a Gaussian (or multivariate)
distribution on `domain`.
"""
function normal_population(domain::ContinuousDomain, mean, sd)
    z = meshpoints(domain)
    h = step_size(domain)
    n = [pdf(Normal(mean, sd), zi) * h for zi in z]
    s = sum(n)
    return s > 0 ? n ./ s : n
end

function normal_population(domain::ProductDomain{N},
                           means::Union{NTuple{N,Real},AbstractVector{<:Real}},
                           sds::Union{NTuple{N,Real},AbstractVector{<:Real}}) where {N}
    length(means) == N && length(sds) == N ||
        throw(DimensionMismatch("means and sds must each have length $N"))
    dists = ntuple(k -> Normal(Float64(means[k]), Float64(sds[k])), N)
    pts = meshpoints(domain)
    w = meshweights(domain)
    n = [prod(pdf(dists[k], pt[k]) for k in 1:N) * w[i] for (i, pt) in enumerate(pts)]
    s = sum(n)
    return s > 0 ? n ./ s : n
end

function normal_population(domain::ProductDomain{N},
                           dist::MultivariateDistribution) where {N}
    length(dist) == N ||
        throw(DimensionMismatch("distribution dimension ($(length(dist))) must match ndims(domain) ($N)"))
    pts = meshpoints(domain)
    w = meshweights(domain)
    buf = Vector{Float64}(undef, N)
    n = Vector{Float64}(undef, length(pts))
    for (i, pt) in enumerate(pts)
        for k in 1:N
            buf[k] = pt[k]
        end
        n[i] = pdf(dist, buf) * w[i]
    end
    s = sum(n)
    return s > 0 ? n ./ s : n
end
