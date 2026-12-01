using EcologicalInterfaces
using Random

@testset "EcologicalInterfaces Adapter" begin
    domain = ContinuousDomain(0.0, 10.0, 40)
    z = meshpoints(domain)
    s = LinearSurvival(1.0, 0.2)
    g = NormalGrowth(1.0, 0.7, 0.8)
    f = FecundityRate(-0.5, 0.25, 2.0, 0.5, 0.8)
    P = PKernel(s, g, domain; eviction=DiscreteExtrema)
    F = FKernel(f, domain; eviction=DiscreteExtrema)
    n0 = uniform_population(domain) .* 100.0
    prob = IPMProblem(P + F, domain, n0, (0, 10))

    @testset "with_parameters (non-mutating)" begin
        @test EcologicalInterfaces.with_parameters(prob, nothing) === prob
        @test EcologicalInterfaces.with_parameters(prob, (;)) === prob

        p2 = EcologicalInterfaces.with_parameters(prob,
                                                  (; s_int=0.0, g_sigma=1.2,
                                                   establishment_prob=0.4))
        @test prob.kernel.subkernels[1].survival.intercept == 1.0
        @test p2.kernel.subkernels[1].survival.intercept == 0.0
        @test p2.kernel.subkernels[1].growth.sigma == 1.2
        @test p2.kernel.subkernels[2].fecundity.establishment_prob == 0.4

        # Lambda should drop when survival intercept and establishment drop
        sol_base = EcologicalInterfaces.simulate(prob; rng=MersenneTwister(1))
        sol_low = EcologicalInterfaces.simulate(p2; rng=MersenneTwister(1))
        @test EcologicalInterfaces.outcome(p2, sol_low).lambda <
              EcologicalInterfaces.outcome(prob, sol_base).lambda
    end

    @testset "apply_action" begin
        @test EcologicalInterfaces.apply_action(prob, nothing) === prob
        @test EcologicalInterfaces.apply_action(prob, no_intervention) === prob

        # Scalar harvest
        p_harv = EcologicalInterfaces.apply_action(prob, (; harvest=0.3))
        K_base = materialize(prob.kernel)
        K_harv = materialize(p_harv.kernel)
        @test K_harv ≈ 0.7 .* K_base atol = 1e-10
        @test sum(prob.n0) ≈ 100.0  # non-mutating

        # Size-dependent harvest function
        p_size_harv = EcologicalInterfaces.apply_action(prob,
                                                        (;
                                                         harvest=zz -> zz > 5.0 ? 0.5 : 0.0))
        K_sh = materialize(p_size_harv.kernel)
        for j in eachindex(z)
            scale_j = z[j] > 5.0 ? 0.5 : 1.0
            @test K_sh[:, j] ≈ scale_j .* K_base[:, j] atol = 1e-10
        end
        @test_throws ArgumentError EcologicalInterfaces.apply_action(prob, (; harvest=1.5))

        # Supplementation: scalar, vector, NamedTuple
        p_supp_s = EcologicalInterfaces.apply_action(prob, (; supplementation=50.0))
        @test sum(p_supp_s.n0) ≈ 150.0
        p_supp_nt = EcologicalInterfaces.apply_action(prob,
                                                      (;
                                                       release=(; amount=25.0, mean=3.0,
                                                                sd=0.5)))
        @test sum(p_supp_nt.n0) ≈ 125.0

        # Function action
        p_fn = EcologicalInterfaces.apply_action(prob, pr -> remake(pr; n0=pr.n0 .* 0.5))
        @test sum(p_fn.n0) ≈ 50.0
    end

    @testset "simulate and outcome (deterministic, stochastic kernel-resampled, demographic)" begin
        sol = EcologicalInterfaces.simulate(prob; rng=MersenneTwister(1))
        @test sol isa IPMSolution
        o = EcologicalInterfaces.outcome(prob, sol)
        @test o isa NamedTuple
        @test all(v -> v isa Real && isfinite(v), values(o))
        @test o.final_abundance ≈ sum(sol.u[end])
        @test o.total_density ≈ sum(sol.u[end])
        @test o.total_abundance ≈ sum(sum(u) for u in sol.u)
        @test 0.0 <= o.mean_size <= 10.0
        @test o.mean_size ≈ dot(z, sol.u[end]) / sum(sol.u[end]) atol = 1e-12
        @test o.lambda ≈ lambda(sol) atol = 1e-6
        @test o.quasi_extinct == 0.0

        # 1-arg outcome fallback has matching keys
        o1 = EcologicalInterfaces.outcome(sol)
        @test keys(o1) == keys(o)
        @test all(v -> v isa Real && isfinite(v), values(o1))

        # StochasticKernelResampled uses rng cleanly for CRN
        P2 = PKernel(LinearSurvival(0.2, 0.15), g, domain; eviction=DiscreteExtrema)
        sprob = IPMProblem(StochasticKernelResampled(), [P + F, P2 + F], domain, n0,
                           (0, 12))
        s1 = EcologicalInterfaces.simulate(sprob; rng=MersenneTwister(77))
        s2 = EcologicalInterfaces.simulate(sprob; rng=MersenneTwister(77))
        s3 = EcologicalInterfaces.simulate(sprob; rng=MersenneTwister(78))
        @test s1.u == s2.u
        @test s1.u != s3.u
        os1 = EcologicalInterfaces.outcome(sprob, s1)
        @test all(v -> v isa Real && isfinite(v), values(os1))

        # Demographic stochasticity preserves CRN and sub-stochasticity under harvest
        dprob = remake(prob; stochasticity=Demographic())
        dprob_h = EcologicalInterfaces.apply_action(dprob, (; harvest=0.2))
        ds1 = EcologicalInterfaces.simulate(dprob_h; rng=MersenneTwister(55))
        ds2 = EcologicalInterfaces.simulate(dprob_h; rng=MersenneTwister(55))
        @test ds1.u == ds2.u
        @test all(v -> v isa Real && isfinite(v),
                  values(EcologicalInterfaces.outcome(dprob_h, ds1)))
    end

    @testset "ipm_from_posterior exported stub" begin
        @test isdefined(IntegralProjectionModels, :ipm_from_posterior)
    end
end
