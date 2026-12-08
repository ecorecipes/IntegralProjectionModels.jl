using Random
using StructuredPopulationCore: quasi_extinction

@testset "Demographic stochasticity (binned IPM)" begin
    rng = Random.Xoshiro(2024)

    domain = ContinuousDomain(0.0, 10.0, 25)
    surv(z) = 0.7                                              # constant survival < 1
    grow(z2, z1) = exp(-((z2 - (z1 + 0.5))^2) / 2) / sqrt(2π) # N(z1+0.5, 1) growth
    fec(z2, z1) = (z1 > 3.0 ? 0.8 : 0.0) *
        exp(-((z2 - 1.0)^2) / (2 * 0.25)) / (0.5 * sqrt(2π))   # recruits near z'=1

    P = PKernel(surv, grow, domain)
    F = FKernel(fec, domain)
    kernel = P + F
    z = meshpoints(domain)
    n0 = round.(Int, 20 .* exp.(-((z .- 5.0) .^ 2) ./ 2))     # integer initial counts

    @testset "ensemble mean tracks deterministic K-iteration" begin
        detsol = solve(IPMProblem(kernel, domain, Float64.(n0), (0, 3)), DirectIteration())

        dprob = IPMProblem(Demographic(), kernel, domain, Float64.(n0), (0, 3))
        reps = 5000
        acc = [zeros(length(z)) for _ in 1:4]
        for _ in 1:reps
            s = solve(dprob, DirectIteration(); rng = rng)
            for tt in 1:4
                acc[tt] .+= s.u[tt]
            end
        end
        for tt in 1:4
            @test isapprox(acc[tt] ./ reps, detsol.u[tt]; rtol = 0.06, atol = 0.25)
        end
    end

    @testset "integer counts, variance, and split requirement" begin
        dprob = IPMProblem(Demographic(), kernel, domain, Float64.(n0), (0, 3))
        s1 = solve(dprob, DirectIteration(); rng = Random.Xoshiro(1))
        s2 = solve(dprob, DirectIteration(); rng = Random.Xoshiro(2))
        @test all(x -> x == round(x) && x >= 0, s1.u[end])
        @test s1.u[end] != s2.u[end]
        @test length(s1.t) == 4

        # A CustomKernel cannot be split into survival vs fecundity -> error
        badprob = IPMProblem(
            Demographic(), CustomKernel((z2, z1) -> 0.5, domain),
            domain, Float64.(n0), (0, 2)
        )
        @test_throws ErrorException solve(badprob, DirectIteration())
    end

    @testset "subcritical model goes extinct (ensemble + quasi_extinction)" begin
        kernel2 = PKernel(z -> 0.2, grow, domain) +
            FKernel(
            (z2, z1) -> (z1 > 3.0 ? 0.1 : 0.0) *
                exp(-((z2 - 1.0)^2) / (2 * 0.25)) / (0.5 * sqrt(2π)),
            domain
        )
        dprob = IPMProblem(Demographic(), kernel2, domain, Float64.(n0), (0, 40))
        totals, _ = demographic_ensemble(dprob; n_reps = 200, rng = rng)
        @test size(totals) == (41, 200)
        qe = quasi_extinction(totals; threshold = 1.0)
        @test qe.prob_extinct > 0.5
    end

    @testset "Exact PGF quasi_extinction (method = :pgf)" begin
        @test extinction_pgf === StructuredPopulationCore.extinction_pgf
        @test demographic_moments === StructuredPopulationCore.demographic_moments
        @test demographic_step_covariance ===
            StructuredPopulationCore.demographic_step_covariance

        # Compact 10-bin mesh with explicit h scaling and exact-sampler regime counts (< 30)
        dom_s = ContinuousDomain(0.0, 10.0, 10)
        z_s = meshpoints(dom_s)
        h_s = step_size(dom_s)
        surv_s(z) = 0.55
        grow_s(z2, z1) = exp(-((z2 - (z1 + 0.3))^2) / 2.0) / sqrt(2π)
        fec_s(z2, z1) = (z1 > 2.0 ? 0.55 : 0.0) *
            exp(-((z2 - 2.0)^2) / 2.0) / sqrt(2π)
        P_s = PKernel(surv_s, grow_s, dom_s)
        F_s = FKernel(fec_s, dom_s)
        k_s = P_s + F_s

        # Verify materialized P and F include exact midpoint mesh scaling h
        P_mat = Matrix{Float64}(materialize(P_s))
        F_mat = Matrix{Float64}(materialize(F_s))
        @test P_mat ≈ [h_s * surv_s(z_s[j]) * grow_s(z_s[i], z_s[j]) for i in 1:10, j in 1:10]
        @test F_mat ≈ [h_s * fec_s(z_s[i], z_s[j]) for i in 1:10, j in 1:10]

        n0_s = [0, 0, 1, 2, 1, 1, 0, 0, 0, 0]
        horizon = 12
        dprob_s = IPMProblem(Demographic(), k_s, dom_s, Float64.(n0_s), (0, horizon))

        qe_pgf = quasi_extinction(dprob_s; threshold = 1.0, method = :pgf)
        ref_curve = StructuredPopulationCore.extinction_pgf(P_mat, F_mat, n0_s, horizon)
        @test qe_pgf isa QuasiExtinctionResult{Float64}
        @test qe_pgf.threshold == 1.0
        @test qe_pgf.cumulative_risk == ref_curve
        @test qe_pgf.prob_extinct == ref_curve[end]
        @test isempty(qe_pgf.extinction_times)
        @test length(qe_pgf.cumulative_risk) == horizon + 1
        @test qe_pgf.cumulative_risk[1] == 0.0
        @test all(diff(qe_pgf.cumulative_risk) .>= -1.0e-15)

        # Any threshold in (0, 1] coincides with absorbing extinction N == 0
        qe_half = quasi_extinction(dprob_s; threshold = 0.5, method = :pgf)
        @test qe_half.threshold == 0.5
        @test qe_half.cumulative_risk == ref_curve
        @test qe_half.mean_time_to_extinction == qe_pgf.mean_time_to_extinction

        # Eviction-corrected kernels (DiscreteExtrema and TruncatedDistributions)
        P_de = PKernel(LinearSurvival(-0.2, 0.05), NormalGrowth(0.5, 0.8, 0.9), dom_s; eviction = DiscreteExtrema)
        F_de = FKernel(FecundityRate(-1.2, 0.05, 2.0, 0.7, 0.6), dom_s; eviction = DiscreteExtrema)
        dprob_de = IPMProblem(Demographic(), P_de + F_de, dom_s, Float64.(n0_s), (0, 8))
        qe_de = quasi_extinction(dprob_de; threshold = 1.0, method = :pgf)
        @test qe_de.cumulative_risk == StructuredPopulationCore.extinction_pgf(
            Matrix{Float64}(materialize(P_de)), Matrix{Float64}(materialize(F_de)), n0_s, 8
        )

        # Pure PKernel (F = 0) and pure FKernel (P = 0) and initially extinct / zero horizon
        qe_ponly = quasi_extinction(
            IPMProblem(Demographic(), P_s, dom_s, Float64.(n0_s), (0, 6));
            threshold = 1.0, method = :pgf
        )
        @test qe_ponly.cumulative_risk ==
            StructuredPopulationCore.extinction_pgf(P_mat, zeros(10, 10), n0_s, 6)

        qe_fonly = quasi_extinction(
            IPMProblem(Demographic(), F_s, dom_s, Float64.(n0_s), (0, 6));
            threshold = 1.0, method = :pgf
        )
        @test qe_fonly.cumulative_risk ==
            StructuredPopulationCore.extinction_pgf(zeros(10, 10), F_mat, n0_s, 6)

        qe_zero = quasi_extinction(
            IPMProblem(Demographic(), k_s, dom_s, zeros(Float64, 10), (0, 5));
            threshold = 1.0, method = :pgf
        )
        @test qe_zero.prob_extinct == 1.0
        @test qe_zero.mean_time_to_extinction == 0.0
        @test qe_zero.cumulative_risk == ones(6)

        qe_h0 = quasi_extinction(
            IPMProblem(Demographic(), k_s, dom_s, Float64.(n0_s), (3, 3));
            threshold = 1.0, method = :pgf
        )
        @test qe_h0.prob_extinct == 0.0
        @test isnan(qe_h0.mean_time_to_extinction)
        @test qe_h0.cumulative_risk == [0.0]

        # Agreement with demographic_ensemble MC in exact-sampler regime (mean < 30)
        mc_reps = 5_000
        totals_mc, _ = demographic_ensemble(
            dprob_s; n_reps = mc_reps, rng = Random.Xoshiro(2026)
        )
        qe_mc = quasi_extinction(totals_mc; threshold = 1.0)
        se_end = sqrt(qe_pgf.prob_extinct * (1.0 - qe_pgf.prob_extinct) / mc_reps)
        @test abs(qe_mc.prob_extinct - qe_pgf.prob_extinct) < 4.0 * se_end
        for τ in 1:horizon
            pτ = qe_pgf.cumulative_risk[τ + 1]
            se_τ = max(sqrt(pτ * (1.0 - pτ) / mc_reps), 1.0 / mc_reps)
            @test abs(qe_mc.cumulative_risk[τ + 1] - pτ) < 4.5 * se_τ
        end
        @test isapprox(
            qe_mc.mean_time_to_extinction, qe_pgf.mean_time_to_extinction; rtol = 0.06
        )

        # 2D ProductDomain PKernel + FKernel exact PGF
        dom2 = ProductDomain(ContinuousDomain(0.0, 6.0, 4), ContinuousDomain(0.0, 4.0, 3))
        P2 = PKernel(
            (x, y) -> 0.5,
            (xp, yp, x, y) -> pdf(Normal(x, 1.0), xp) * pdf(Normal(y, 1.0), yp),
            dom2
        )
        F2 = FKernel(
            (xp, yp, x, y) -> 0.4 * pdf(Normal(1.5, 0.8), xp) * pdf(Normal(1.0, 0.7), yp),
            dom2
        )
        n0_2d = zeros(Int, 12)
        n0_2d[5] = 2
        n0_2d[8] = 1
        prob2d = IPMProblem(Demographic(), P2 + F2, dom2, Float64.(n0_2d), (0, 6))
        qe_2d = quasi_extinction(prob2d; threshold = 1.0, method = :pgf)
        @test qe_2d.cumulative_risk == StructuredPopulationCore.extinction_pgf(
            Matrix{Float64}(materialize(P2)), Matrix{Float64}(materialize(F2)), n0_2d, 6
        )

        # Time-varying exact PGF with explicit kernel_seq
        P_bad = PKernel(z -> 0.25, grow_s, dom_s)
        F_bad = FKernel((z2, z1) -> 0.2 * fec_s(z2, z1), dom_s)
        k_bad = P_bad + F_bad
        seq = [1, 2, 1, 2, 2, 1]
        prob_seq = IPMProblem(
            SimpleIPM(), DensityIndependent(), Demographic(),
            [k_s, k_bad], dom_s, Float64.(n0_s), (0, 6)
        )
        qe_tv = quasi_extinction(prob_seq; threshold = 1.0, method = :pgf, kernel_seq = seq)
        P_bad_mat = Matrix{Float64}(materialize(P_bad))
        F_bad_mat = Matrix{Float64}(materialize(F_bad))
        Ps_ref = [idx == 1 ? P_mat : P_bad_mat for idx in seq]
        Fs_ref = [idx == 1 ? F_mat : F_bad_mat for idx in seq]
        @test qe_tv.cumulative_risk ==
            StructuredPopulationCore.extinction_pgf(Ps_ref, Fs_ref, n0_s)

        # Strict typed error refusals (never silently fall back to MC)
        dd_prob = IPMProblem(
            SimpleIPM(), DensityDependent(), Demographic(),
            (n, t, p) -> k_s, dom_s, Float64.(n0_s), (0, 5)
        )
        @test_throws ArgumentError quasi_extinction(dd_prob; threshold = 1.0, method = :pgf)

        det_prob = IPMProblem(k_s, dom_s, Float64.(n0_s), (0, 5))
        @test_throws ArgumentError quasi_extinction(det_prob; threshold = 1.0, method = :pgf)

        env = MarkovEnvironment([0.7 0.3; 0.4 0.6])
        skr_prob = IPMProblem([k_s, k_bad], env, dom_s, Float64.(n0_s), (0, 5))
        @test_throws ArgumentError quasi_extinction(skr_prob; threshold = 1.0, method = :pgf)

        # Non-absorbing thresholds refused
        @test_throws ArgumentError quasi_extinction(dprob_s; threshold = 5.0, method = :pgf)
        @test_throws ArgumentError quasi_extinction(dprob_s; threshold = 1.01, method = :pgf)
        @test_throws ArgumentError quasi_extinction(dprob_s; threshold = 0.0, method = :pgf)
        @test_throws ArgumentError quasi_extinction(dprob_s; threshold = -1.0, method = :pgf)
        @test_throws ArgumentError quasi_extinction(dprob_s; threshold = NaN, method = :pgf)

        # Unsupported kernels / missing kernel_seq / normalize / env_state / invalid method
        bad_custom = IPMProblem(
            Demographic(), CustomKernel((z2, z1) -> 0.5, dom_s),
            dom_s, Float64.(n0_s), (0, 3)
        )
        @test_throws ArgumentError quasi_extinction(bad_custom; threshold = 1.0, method = :pgf)
        bad_mat = IPMProblem(
            Demographic(), MatrixKernel(P_mat .+ F_mat),
            dom_s, Float64.(n0_s), (0, 3)
        )
        @test_throws ArgumentError quasi_extinction(bad_mat; threshold = 1.0, method = :pgf)
        @test_throws ArgumentError quasi_extinction(prob_seq; threshold = 1.0, method = :pgf)
        @test_throws DimensionMismatch quasi_extinction(
            prob_seq; threshold = 1.0, method = :pgf, kernel_seq = [1, 2]
        )
        @test_throws ArgumentError quasi_extinction(
            prob_seq; threshold = 1.0, method = :pgf, kernel_seq = [1, 3, 1, 2, 1, 2]
        )
        @test_throws ArgumentError quasi_extinction(
            remake(dprob_s; normalize = true); threshold = 1.0, method = :pgf
        )
        @test_throws ArgumentError quasi_extinction(
            remake(dprob_s; env_state = env); threshold = 1.0, method = :pgf
        )
        @test_throws ArgumentError quasi_extinction(dprob_s; method = :bogus)
    end
end
