"""
Analytic individual-level samplers for the parametric vital-rate types, extending
the `StructuredPopulationCore` sampler interface used by individual-based
(agent / ECS) realizations. (`sample_survives` uses the Core default, since
survival types are probability callables.)
"""

import StructuredPopulationCore: sample_growth, expected_offspring, sample_recruit

# --- Growth (sample the next trait of a survivor) ---

function sample_growth(rng::AbstractRNG, g::NormalGrowth, z, domain::ContinuousDomain)
    return g.intercept + g.slope * z + g.sigma * randn(rng)
end

function sample_growth(rng::AbstractRNG, g::LogNormalGrowth, z, domain::ContinuousDomain)
    return exp(g.intercept + g.slope * z + g.sigma * randn(rng))
end

# --- Expected per-parent offspring count ---

function expected_offspring(f::FecundityRate, z, domain::ContinuousDomain)
    return f.establishment_prob * exp(f.intercept + f.slope * z)
end

function expected_offspring(f::LogisticFecundityRate, z, domain::ContinuousDomain)
    return logistic(f.repr_int + f.repr_slope * z) * exp(f.seed_int + f.seed_slope * z)
end

# --- Recruit trait (offspring size) ---

function sample_recruit(rng::AbstractRNG, f::FecundityRate, z, domain::ContinuousDomain)
    return f.recruit_mean + f.recruit_sd * randn(rng)
end

function sample_recruit(rng::AbstractRNG, f::LogisticFecundityRate, z,
                        domain::ContinuousDomain)
    return f.recruit_mean + f.recruit_sd * randn(rng)
end

function sample_recruit(rng::AbstractRNG, r::RecruitmentDistribution, z,
                        domain::ContinuousDomain)
    return r.mean + r.sd * randn(rng)
end
