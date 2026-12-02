@testset "Eviction Correction" begin
    @testset "Truncated distributions" begin
        domain = ContinuousDomain(0.0, 10.0, 100)
        g = NormalGrowth(5.0, 0.0, 2.0)  # constant mean=5, sd=2

        # Without correction, mass is lost outside [0,10]
        z = meshpoints(domain)
        h = step_size(domain)

        # Raw growth column sum (should be < 1 due to truncation)
        raw_sum = sum(g(zi, 5.0) * h for zi in z)
        @test raw_sum < 1.0

        # With truncated correction, should integrate to ≈ 1
        corrected_sum = sum(truncated_growth(g, zi, 5.0, domain) * h for zi in z)
        @test corrected_sum ≈ 1.0 atol = 0.02

        # PKernel with truncation
        s = ConstantSurvival(1.0)
        P_trunc = PKernel(s, g, domain; eviction = TruncatedDistributions)
        K = materialize(P_trunc)
        # Column sums should be close to 1 (survival = 1)
        for j in 1:100
            @test sum(K[:, j]) ≈ 1.0 atol = 0.02
        end
    end

    @testset "Discrete extrema" begin
        K = rand(10, 10) .* 0.08  # small values, columns sum < 1
        K_copy = copy(K)
        apply_discrete_extrema!(K)

        # Columns in first half should have mass added to row 1
        # Columns in second half should have mass added to last row
        for j in 1:5
            deficit = 1.0 - sum(K_copy[:, j])
            @test K[1, j] ≈ K_copy[1, j] + deficit
        end
        for j in 6:10
            deficit = 1.0 - sum(K_copy[:, j])
            @test K[10, j] ≈ K_copy[10, j] + deficit
        end
    end

    @testset "Discrete extrema does not erase mortality in PKernel" begin
        domain = ContinuousDomain(0.0, 10.0, 100)
        z = meshpoints(domain)
        g = NormalGrowth(5.0, 0.0, 3.0)  # wide growth: significant mass outside [0, 10]

        # Constant survival s = 0.6 (< 1): column sums must equal ~0.6, NEVER 1.0!
        s_const = ConstantSurvival(0.6)
        P_no = materialize(PKernel(s_const, g, domain; eviction = NoCorrection))
        P_ext = materialize(PKernel(s_const, g, domain; eviction = DiscreteExtrema))
        P_trunc = materialize(PKernel(s_const, g, domain; eviction = TruncatedDistributions))

        for j in 1:100
            @test sum(P_no[:, j]) < 0.56  # substantial eviction without correction
            @test sum(P_ext[:, j]) ≈ 0.6 atol = 0.01
            @test sum(P_ext[:, j]) < 0.99  # mortality (0.4) is NEVER erased!
            @test sum(P_trunc[:, j]) ≈ 0.6 atol = 0.01
        end

        # Boundary bins receive lower-tail (< L) and upper-tail (> U) mass scaled by s
        d = Normal(5.0, 3.0)
        @test P_ext[1, 50] - P_no[1, 50] ≈ 0.6 * cdf(d, 0.0) atol = 1.0e-12
        @test P_ext[end, 50] - P_no[end, 50] ≈ 0.6 * ccdf(d, 10.0) atol = 1.0e-12

        # Size-dependent survival s(z) < 1: every column sum tracks s(z[j])
        s_lin = LinearSurvival(-1.0, 0.25)
        g_size = NormalGrowth(0.5, 0.95, 2.0)
        P_lin_ext = materialize(PKernel(s_lin, g_size, domain; eviction = DiscreteExtrema))
        for j in 1:100
            sj = s_lin(z[j])
            @test sj < 1.0
            @test sum(P_lin_ext[:, j]) ≈ sj atol = 0.01
            @test sum(P_lin_ext[:, j]) < 1.0
        end

        # Custom growth rate (no analytical CDF) still preserves mortality
        g_custom = CustomVitalRate((zp, zz) -> pdf(Normal(5.0, 3.0), zp))
        P_cust_ext = materialize(
            PKernel(
                ConstantSurvival(0.5), g_custom, domain;
                eviction = DiscreteExtrema
            )
        )
        for j in 1:100
            @test sum(P_cust_ext[:, j]) ≈ 0.5 atol = 1.0e-10
        end
    end

    @testset "FKernel eviction correction for structured fecundity" begin
        domain = ContinuousDomain(0.0, 10.0, 100)
        z = meshpoints(domain)
        # Recruit size centered near lower boundary -> substantial lower-tail eviction
        fec = FecundityRate(0.2, 0.1, 0.5, 1.5, 0.8)
        F_no = materialize(FKernel(fec, domain; eviction = NoCorrection))
        F_trunc = materialize(FKernel(fec, domain; eviction = TruncatedDistributions))
        F_ext = materialize(FKernel(fec, domain; eviction = DiscreteExtrema))

        for j in 1:100
            expected_j = 0.8 * exp(0.2 + 0.1 * z[j])
            @test sum(F_no[:, j]) < 0.75 * expected_j
            @test sum(F_trunc[:, j]) ≈ expected_j rtol = 0.02
            @test sum(F_ext[:, j]) ≈ expected_j rtol = 0.02
        end

        # LogisticFecundityRate eviction correction
        lfec = LogisticFecundityRate(-1.0, 0.3, 0.5, 0.1, 0.5, 1.5)
        LF_ext = materialize(FKernel(lfec, domain; eviction = DiscreteExtrema))
        LF_trunc = materialize(FKernel(lfec, domain; eviction = TruncatedDistributions))
        for j in [1, 50, 100]
            expected_j = (1 / (1 + exp(-(-1.0 + 0.3 * z[j])))) * exp(0.5 + 0.1 * z[j])
            @test sum(LF_ext[:, j]) ≈ expected_j rtol = 0.02
            @test sum(LF_trunc[:, j]) ≈ expected_j rtol = 0.02
        end
    end

    @testset "Discrete extrema does not renormalize fecundity/custom kernels" begin
        domain = ContinuousDomain(0.0, 1.0, 5)
        fec = FKernel(
            CustomVitalRate((z_prime, z) -> 3.0), domain;
            eviction = DiscreteExtrema
        )
        custom = CustomKernel((z_prime, z) -> 3.0, domain; eviction = DiscreteExtrema)

        @test materialize(fec) ≈
            materialize(FKernel(CustomVitalRate((z_prime, z) -> 3.0), domain))
        @test materialize(custom) ≈ materialize(CustomKernel((z_prime, z) -> 3.0, domain))
    end
end
