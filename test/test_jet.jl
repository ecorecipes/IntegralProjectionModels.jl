using JET
using IntegralProjectionModels
using Test

@testset "JET static analysis" begin
    JET.test_package(
        IntegralProjectionModels;
        target_modules = (IntegralProjectionModels,),
        toplevel_logger = nothing,
    )
end
