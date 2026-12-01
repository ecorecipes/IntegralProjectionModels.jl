# Tests for the Catlab extension (`IntegralProjectionModelsCatlabExt`).
# Included from `runtests.jl` whenever Catlab is available in the environment.
using Catlab
using Catlab.Programs: @relation

@testset "IntegralProjectionModelsCatlabExt" begin
    dom = ContinuousDomain(0.0, 5.0, 20)
    k1(y, x) = exp(-0.5 * (y - 0.8x)^2)
    k2(y, x) = 0.2 * exp(-0.5 * (y - 1.0)^2)
    sub_kernels = Dict(:survive_grow => k1, :reproduce => k2)
    K_expected = compose_kernels(sub_kernels, dom)

    # Single-junction UWD does not warn and equals additive sum on the shared domain
    uwd1 = @relation (z,) begin
        survive_grow(z)
        reproduce(z)
    end
    K1 = @test_logs compose_from_uwd(uwd1, sub_kernels, dom)
    @test K1 ≈ K_expected

    # Multi-junction UWD warns that junction wiring is ignored
    uwd2 = @relation (z, z_new) begin
        survive_grow(z, z_new)
        reproduce(z, z_new)
    end
    K2 = @test_logs (:warn, r"ignores UWD junction wiring") compose_from_uwd(uwd2,
                                                                             sub_kernels,
                                                                             dom)
    @test K2 ≈ K_expected

    # Missing box kernel throws an error
    @test_throws ErrorException compose_from_uwd(uwd1, Dict(:survive_grow => k1), dom)

    # Regression: IntegralProjectionModelsCatlabExt must NOT pirate/hijack coarsen(::Matrix, ::FinFunction)
    ext_mod = Base.get_extension(IntegralProjectionModels,
                                 :IntegralProjectionModelsCatlabExt)
    @test ext_mod !== nothing
    @test !any(m -> m.module === ext_mod, methods(coarsen))
end
