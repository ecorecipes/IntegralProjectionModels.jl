using Turing
using Random

@testset "IntegralProjectionModelsTuringExt" begin
    ext = Base.get_extension(IntegralProjectionModels, :IntegralProjectionModelsTuringExt)
    @test ext !== nothing

    # Model instantiation works without StatsFuns UndefVarError
    m = ext.ipm_vital_rates([1.0, 2.0, 3.0], [1, 1, 0],
                            [1.0, 2.0], [1.5, 2.4],
                            [1.0, 2.0, 3.0], [0, 2, 5])
    @test m !== nothing

    # Logjoint evaluation executes survival likelihood (_logistic) cleanly
    lp = Turing.logjoint(m,
                         (s_int=1.0, s_slope=0.2,
                          g_int=0.5, g_slope=0.8, g_sigma=0.5,
                          f_int=0.0, f_slope=0.3))
    @test isfinite(lp)

    # ipm_from_posterior works on chain-like posterior draws with deterministic rng
    mock_chain = Dict(:s_int => [1.0, 1.2, 0.8, 1.1],
                      :s_slope => [0.2, 0.25, 0.15, 0.22],
                      :g_int => [0.5, 0.6, 0.4, 0.55],
                      :g_slope => [0.8, 0.82, 0.78, 0.81],
                      :g_sigma => [0.6, 0.5, 0.7, 0.55],
                      :f_int => [-0.5, -0.4, -0.6, -0.45],
                      :f_slope => [0.2, 0.22, 0.18, 0.21])
    domain = ContinuousDomain(0.0, 10.0, 20)
    probs_all = ipm_from_posterior(mock_chain, domain; recruit_mean=2.0, recruit_sd=0.5)
    @test length(probs_all) == 4
    @test all(p -> p isa IPMProblem, probs_all)
    @test all(p -> lambda(solve(p, EigenAnalysis())) > 0, probs_all)

    # Subsampling with explicit rng is reproducible
    p_s1 = ipm_from_posterior(mock_chain, domain; samples=3, rng=MersenneTwister(11))
    p_s2 = ipm_from_posterior(mock_chain, domain; samples=3, rng=MersenneTwister(11))
    @test length(p_s1) == 3
    @test [p.kernel.subkernels[1].survival.intercept for p in p_s1] ==
          [p.kernel.subkernels[1].survival.intercept for p in p_s2]
end
