"""
Abstract type hierarchy for vital rates.

All vital rate types are callable structs with plain numeric fields,
making them compatible with automatic differentiation.
"""
abstract type AbstractVitalRate end

"""
    AbstractSurvivalRate <: AbstractVitalRate

Abstract supertype for callable survival-probability vital rates `s(z)`.
"""
abstract type AbstractSurvivalRate <: AbstractVitalRate end

"""
    AbstractGrowthRate <: AbstractVitalRate

Abstract supertype for callable growth-density vital rates `g(z', z)`.
"""
abstract type AbstractGrowthRate <: AbstractVitalRate end

"""
    AbstractFecundityRate <: AbstractVitalRate

Abstract supertype for callable fecundity-kernel vital rates `f(z', z)`.
"""
abstract type AbstractFecundityRate <: AbstractVitalRate end

"""
    AbstractRecruitmentRate <: AbstractVitalRate

Abstract supertype for callable recruit-size distribution vital rates.
"""
abstract type AbstractRecruitmentRate <: AbstractVitalRate end

# logistic(x) imported from StatsFuns in main module
