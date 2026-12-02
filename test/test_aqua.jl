using Aqua
using IntegralProjectionModels
using Test

@testset "Aqua.jl" begin
    Aqua.test_all(IntegralProjectionModels)
end
