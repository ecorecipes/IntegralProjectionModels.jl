using EcologicalInterfaces
using Random
using ResilienceCore: ResilienceCore

@testset "Track B.5 IPM features" begin
    @testset "IPM LTRE parity (fixed, random, vital-rate)" begin
        dom = ContinuousDomain(0.0, 20.0, 20)
        make_k(p) = PKernel(
            LinearSurvival(p.s0, p.s1), NormalGrowth(p.g0, p.g1, p.gsd),
            dom
        ) +
            FKernel(FecundityRate(p.f0, p.f1, 2.0, 0.8, 0.5), dom)
        p_ref = (s0 = 0.8, s1 = 0.12, g0 = 1.0, g1 = 0.85, gsd = 0.8, f0 = -1.0, f1 = 0.1)
        p_trt = (s0 = 1.1, s1 = 0.12, g0 = 1.0, g1 = 0.85, gsd = 0.8, f0 = -0.8, f1 = 0.1)

        k_ref = make_k(p_ref)
        k_trt = make_k(p_trt)
        res = ltre(k_trt, k_ref)
        @test res isa LTREResult
        @test size(res.contributions) == (20, 20)
        @test abs(sum(res.contributions) - res.delta_lambda) < 0.02
        @test res.delta_lambda ≈ lambda(k_trt) - lambda(k_ref) atol = 1.0e-10

        # Problem-level LTRE
        n0 = uniform_population(dom)
        prob_ref = IPMProblem(k_ref, dom, n0, (0, 20))
        prob_trt = IPMProblem(k_trt, dom, n0, (0, 20))
        @test ltre(prob_trt, prob_ref).delta_lambda ≈ res.delta_lambda

        # Vital-rate / parameter-level fixed-design LTRE
        vr_res = ltre(make_k, p_trt, p_ref)
        @test abs(sum(values(vr_res.contributions)) - vr_res.delta_lambda) < 1.0e-3
        @test vr_res.contributions.s0 > 0
        @test vr_res.contributions.f0 > 0
        @test vr_res.differences.s1 == 0.0

        # Random-design LTRE (matrix-level on compact mesh & parameter-level)
        small_dom = ContinuousDomain(0.0, 15.0, 10)
        make_small(p) = PKernel(
            LinearSurvival(p.s0, 0.1), NormalGrowth(1.0, 0.8, 0.7),
            small_dom
        ) +
            FKernel(FecundityRate(p.f0, 0.08, 2.0, 0.6, 0.5), small_dom)
        samples = [(s0 = 0.7 + 0.1 * i, f0 = -1.0 + 0.05 * i) for i in 1:5]
        r_mat = ltre_random([make_small(s) for s in samples])
        @test r_mat isa RandomLTREResult
        @test r_mat.var_lambda > 0
        @test abs(sum(r_mat.contributions) - r_mat.var_lambda) / r_mat.var_lambda < 0.15

        r_vr = ltre_random(make_small, samples)
        @test size(r_vr.contributions) == (2, 2)
        @test abs(sum(r_vr.contributions) - r_vr.var_lambda) / r_vr.var_lambda < 0.15
    end

    @testset "MarkovEnvironment, stoch_lambda, project & quasi_extinction" begin
        dom = ContinuousDomain(0.0, 20.0, 25)
        k_good = PKernel(LinearSurvival(1.5, 0.15), NormalGrowth(1.0, 0.85, 0.8), dom) +
            FKernel(FecundityRate(-0.3, 0.1, 2.0, 0.7, 0.8), dom)
        k_bad = PKernel(LinearSurvival(-0.5, 0.05), NormalGrowth(0.5, 0.75, 0.8), dom) +
            FKernel(FecundityRate(-1.8, 0.05, 2.0, 0.7, 0.3), dom)
        env = MarkovEnvironment([0.7 0.3; 0.5 0.5])
        n0 = 20.0 .* uniform_population(dom)

        prob = IPMProblem([k_good, k_bad], env, dom, n0, (0, 25))
        sol1 = project(prob; rng = Xoshiro(321))
        sol2 = solve(prob, DirectIteration(); rng = Xoshiro(321))
        @test sol1.u == sol2.u
        @test sol1.lambdas == sol2.lambdas

        λs1 = stoch_lambda(prob; n_steps = 1500, burn_in = 150, rng = Xoshiro(42))
        λs2 = stoch_lambda([k_good, k_bad], env; n_steps = 1500, burn_in = 150, rng = Xoshiro(42))
        @test λs1 == λs2
        @test lambda(k_bad) < λs1 < lambda(k_good)

        qe1 = quasi_extinction(prob; threshold = 5.0, n_reps = 30, rng = Xoshiro(19))
        qe2 = quasi_extinction(
            [k_good, k_bad], env, n0, 25;
            threshold = 5.0, n_reps = 30, rng = Xoshiro(19)
        )
        @test qe1 isa QuasiExtinctionResult
        @test qe1.prob_extinct == qe2.prob_extinct
        @test qe1.cumulative_risk == qe2.cumulative_risk
        @test 0.0 <= qe1.prob_extinct <= 1.0
    end

    @testset "2D Continuous Domains (ProductDomain): separable & coupled host-size × pathogen-load" begin
        dx_dom = ContinuousDomain(0.0, 10.0, 8)   # host body size x
        dy_dom = ContinuousDomain(0.0, 6.0, 6)    # log pathogen load y
        dom2d = ProductDomain(dx_dom, dy_dom)
        @test ndims(dom2d) == 2
        @test nstates(dom2d) == 48

        # 1) Separable (Kronecker) ProductKernel vs general 2D CustomKernel
        k1 = PKernel(LinearSurvival(1.0, 0.1), NormalGrowth(1.0, 0.8, 0.9), dx_dom) +
            FKernel(FecundityRate(-0.6, 0.08, 2.0, 0.7, 0.5), dx_dom)
        k2 = CustomKernel((yp, y) -> pdf(Normal(0.5 + 0.7 * y, 0.8), yp), dy_dom)
        pk = ProductKernel(k1, k2)
        M_kron = materialize(pk)
        @test size(M_kron) == (48, 48)

        M1 = materialize(k1)
        M2 = materialize(k2)
        @test M_kron ≈ kron(M2, M1) atol = 1.0e-14

        # Check exact agreement with general 2D CustomKernel evaluating K1(x',x) * K2(y',y)
        K1_fn(xp, x) = (
            LinearSurvival(1.0, 0.1)(x) * NormalGrowth(1.0, 0.8, 0.9)(xp, x) +
                FecundityRate(-0.6, 0.08, 2.0, 0.7, 0.5)(xp, x)
        )
        K2_fn(yp, y) = pdf(Normal(0.5 + 0.7 * y, 0.8), yp)
        k_gen = CustomKernel((zp, z) -> K1_fn(zp[1], z[1]) * K2_fn(zp[2], z[2]), dom2d)
        M_gen = materialize(k_gen)
        @test M_kron ≈ M_gen atol = 1.0e-13

        # Separable spectrum: λ(K1 ⊗ K2) = λ(K1) * λ(K2) and w = vec(w1 * w2')
        @test lambda(pk) ≈ lambda(k1) * lambda(k2) rtol = 1.0e-10
        w1 = stable_distribution(k1)
        w2 = stable_distribution(k2)
        w2d = stable_distribution(pk)
        @test w2d ≈ vec(w1 * transpose(w2)) atol = 1.0e-8
        @test marginal(dom2d, w2d, 1) ≈ w1 atol = 1.0e-8
        @test marginal(dom2d, w2d, 2) ≈ w2 atol = 1.0e-8

        # 2) Coupled 2D IPM: host body size x × pathogen load y (Chytridiomycosis-style)
        # Survival drops with pathogen load y and rises with body size x
        surv2d(x, y) = 1.0 / (1.0 + exp(-(1.2 + 0.15 * x - 0.35 * y)))
        # Joint growth: body size grows slower under high pathogen load; pathogen load
        # partially clears in larger hosts
        function growth2d(xp, yp, x, y)
            gx = pdf(Normal(1.0 + 0.82 * x - 0.12 * y, 0.8), xp)
            gy = pdf(Normal(0.6 + 0.7 * y - 0.04 * x, 0.7), yp)
            return gx * gy
        end
        # Fecundity: offspring born small with low initial pathogen load; depressed by parent load
        function fec2d(xp, yp, x, y)
            offspring = exp(-0.4 + 0.12 * x - 0.15 * y)
            return offspring * pdf(Normal(1.5, 0.7), xp) * pdf(Normal(0.8, 0.6), yp)
        end

        P2 = PKernel(surv2d, growth2d, dom2d)
        F2 = FKernel(fec2d, dom2d)
        K2d = P2 + F2

        n0_u = uniform_population(dom2d)
        n0_p = point_population(dom2d, (5.0, 2.0))
        n0_n = normal_population(dom2d, (4.0, 2.0), (1.5, 1.0))
        @test sum(n0_u) ≈ 1.0
        @test sum(n0_p) ≈ 1.0
        @test sum(n0_n) ≈ 1.0

        prob2d = IPMProblem(K2d, dom2d, n0_n, (0, 25))
        sol2d = project(prob2d)
        @test sol2d isa IPMSolution
        @test length(sol2d.t) == 26
        @test length(sol2d.u[end]) == 48

        λ2d = lambda(K2d)
        w_c = stable_distribution(K2d)
        v_c = reproductive_value(K2d)
        S_c = sensitivity(K2d)
        E_c = elasticity(K2d)
        R0_2d = net_repro_rate(K2d)
        @test λ2d > 0
        @test sum(w_c) ≈ 1.0 atol = 1.0e-8
        @test dot(v_c, w_c) ≈ 1.0 atol = 1.0e-6
        @test size(S_c) == (48, 48)
        @test sum(E_c) ≈ 1.0 atol = 1.0e-4
        @test R0_2d ≈ net_repro_rate(P2, F2) atol = 1.0e-10
        @test R0_2d ≈ net_repro_rate(prob2d) atol = 1.0e-10
        # Threshold theorem: (R0 > 1) == (λ > 1)
        @test (R0_2d > 1.0) == (λ2d > 1.0)

        # ResilienceCore integration on 2D IPM
        op2d = linearise(prob2d)
        @test op2d isa ResilienceCore.ProjectionMatrix
        @test length(op2d.weights) == 48
        @test all(x -> x ≈ cell_measure(dom2d), op2d.weights)
        @test ResilienceCore.growth_rate(op2d) ≈ λ2d atol = 1.0e-8
    end

    @testset "PeriodicIPM (seasonal kernels)" begin
        dom = ContinuousDomain(0.0, 15.0, 12)
        k_spring = PKernel(LinearSurvival(1.2, 0.1), NormalGrowth(1.2, 0.85, 0.7), dom) +
            FKernel(FecundityRate(-0.4, 0.08, 2.0, 0.6, 0.6), dom)
        k_autumn = PKernel(LinearSurvival(0.6, 0.08), NormalGrowth(0.4, 0.9, 0.6), dom)
        k_winter = PKernel(LinearSurvival(0.2, 0.05), NormalGrowth(0.0, 0.95, 0.5), dom)

        pi = PeriodicIPM(
            [k_spring, k_autumn, k_winter];
            phase_names = [:spring, :autumn, :winter]
        )
        @test period(pi) == 3
        @test length(pi) == 3

        mats = materialize(pi)
        @test periodic_monodromy(pi, 1) ≈ mats[3] * mats[2] * mats[1]
        @test periodic_monodromy(pi, 2) ≈ mats[1] * mats[3] * mats[2]
        @test periodic_monodromy(pi, 3) ≈ mats[2] * mats[1] * mats[3]

        λ_ann = lambda(pi)
        λ_step = lambda(pi; per_step = true)
        @test λ_step ≈ λ_ann^(1 / 3) atol = 1.0e-10

        ws = stable_distribution(pi)
        vs = reproductive_value(pi)
        for k in 1:3
            @test sum(ws[k]) ≈ 1.0 atol = 1.0e-8
            @test dot(vs[k], ws[k]) ≈ 1.0 atol = 1.0e-6
            pushed = mats[k] * ws[k]
            @test pushed ./ sum(pushed) ≈ ws[mod1(k + 1, 3)] atol = 1.0e-7
        end

        # Seasonal elasticities sum to 1 per phase, sensitivities match finite differences
        Ss = sensitivity(pi)
        Es = elasticity(pi)
        for k in 1:3
            @test sum(Es[k]) ≈ 1.0 atol = 1.0e-5
        end
        # Spot-check finite differences on a couple of entries of phase 1
        eps_fd = 1.0e-6
        for (i, j) in ((1, 5), (4, 8), (6, 6))
            m_plus = [copy(M) for M in mats]
            m_minus = [copy(M) for M in mats]
            m_plus[1][i, j] += eps_fd
            m_minus[1][i, j] -= eps_fd
            fd = (
                lambda(periodic_monodromy(m_plus, 1)) -
                    lambda(periodic_monodromy(m_minus, 1))
            ) /
                (2 * eps_fd)
            @test Ss[1][i, j] ≈ fd atol = 1.0e-5
        end

        # Project periodic IPM & ResilienceCore.linearise
        sol_p = project(pi, ws[1], 9; start_phase = 1)
        @test sol_p isa IPMSolution
        @test sum(sol_p.u[4]) / sum(sol_p.u[1]) ≈ λ_ann rtol = 1.0e-6
        op_p = linearise(pi)
        @test op_p isa ResilienceCore.PeriodicOperator
        @test ResilienceCore.growth_rate(op_p) ≈ λ_step atol = 1.0e-8
    end

    @testset "Transient attenuation & inertia (Stott et al. 2011) on IPMs" begin
        dom = ContinuousDomain(0.0, 20.0, 25)
        k = PKernel(LinearSurvival(1.0, 0.12), NormalGrowth(1.0, 0.85, 0.8), dom) +
            FKernel(FecundityRate(-0.5, 0.1, 2.0, 0.7, 0.6), dom)
        n0 = point_population(dom, 2.0)
        prob = IPMProblem(k, dom, n0, (0, 20))

        rho1_up = first_step_amplification(k)
        rho1_lo = first_step_attenuation(k)
        rmax_lo = max_attenuation(k)
        up_in = upper_inertia(k)
        lo_in = lower_inertia(k)
        ts = transient_summary(prob)

        @test 0.0 <= rmax_lo <= rho1_lo <= 1.0 <= rho1_up <= ts.max_amplification
        @test 0.0 <= rmax_lo <= lo_in <= 1.0 <= up_in <= ts.max_amplification
        @test first_step_attenuation(prob) ≈ rho1_lo atol = 1.0e-10
        @test upper_inertia(prob) ≈ up_in atol = 1.0e-10
        @test lower_inertia(prob) ≈ lo_in atol = 1.0e-10

        ci = case_inertia(prob)
        ca = case_attenuation(prob)
        @test lo_in - 1.0e-10 <= ci <= up_in + 1.0e-10
        @test rmax_lo - 1.0e-10 <= ca <= 1.0 + 1.0e-10
    end

    @testset "EcologicalInterfaces resilience & demographic effective_size on IPMs" begin
        dom = ContinuousDomain(0.0, 20.0, 20)
        k = PKernel(LinearSurvival(1.0, 0.12), NormalGrowth(1.0, 0.85, 0.8), dom) +
            FKernel(FecundityRate(-0.5, 0.1, 2.0, 0.7, 0.6), dom)
        n0 = 100.0 .* uniform_population(dom)
        prob = IPMProblem(k, dom, n0, (0, 20))

        @test evaluate_resilience(AsymptoticResilience(), prob).value ≈
            log(damping_ratio(prob)) atol = 1.0e-8
        @test evaluate_resilience(TransientReactivity(), prob).value ≈
            log(first_step_amplification(prob)) atol = 1.0e-8
        @test evaluate_resilience(TransientAttenuation(), prob).value ≈
            first_step_attenuation(prob) atol = 1.0e-8
        @test evaluate_resilience(TransientInertia(; mode = :upper), prob).value ≈
            upper_inertia(prob) atol = 1.0e-8
        @test evaluate_resilience(TransientInertia(; mode = :lower), prob).value ≈
            lower_inertia(prob) atol = 1.0e-8
        @test evaluate_resilience(TransientInertia(; mode = :case), prob).value ≈
            case_inertia(prob) atol = 1.0e-8

        # PersistenceResilience on Markov IPMProblem
        k_bad = PKernel(LinearSurvival(-0.5, 0.05), NormalGrowth(0.5, 0.75, 0.8), dom) +
            FKernel(FecundityRate(-1.8, 0.05, 2.0, 0.7, 0.3), dom)
        env = MarkovEnvironment([0.7 0.3; 0.5 0.5])
        sprob = IPMProblem([k, k_bad], env, dom, 10.0 .* uniform_population(dom), (0, 20))
        rp = evaluate_resilience(
            PersistenceResilience(; horizon = 12, threshold = 2.0), sprob;
            n_reps = 25, rng = Xoshiro(9)
        )
        @test rp isa ResilienceEstimate
        @test rp.endpoint == :persistence_probability
        @test 0.0 <= rp.value <= 1.0
        @test haskey(rp.metadata, :se)
        @test rp.metadata[:se] ≈
            sqrt(rp.metadata.prob_extinct * (1.0 - rp.metadata.prob_extinct) / 25)
        @test rp.metadata[:method] == :mc

        # Seeded default reproducibility (no explicit rng required)
        rp_def1 = evaluate_resilience(
            PersistenceResilience(; horizon = 12, threshold = 2.0), sprob;
            n_reps = 25
        )
        rp_def2 = evaluate_resilience(
            PersistenceResilience(; horizon = 12, threshold = 2.0), sprob;
            n_reps = 25
        )
        @test rp_def1.value == rp_def2.value
        @test rp_def1.metadata[:se] == rp_def2.metadata[:se]

        # PersistenceResilience with exact PGF on Demographic IPMProblem (threshold = 1.0)
        n0_demo = zeros(Float64, 20)
        n0_demo[4] = 2.0
        n0_demo[6] = 2.0
        dprob_ipm = IPMProblem(Demographic(), k_bad, dom, n0_demo, (0, 20))
        rp_auto = evaluate_resilience(
            PersistenceResilience(; horizon = 10, threshold = 1.0), dprob_ipm
        )
        rp_pgf = evaluate_resilience(
            PersistenceResilience(; horizon = 10, threshold = 1.0), dprob_ipm;
            method = :pgf
        )
        qe_ref = quasi_extinction(
            remake(dprob_ipm; tspan = (0, 10)); threshold = 1.0, method = :pgf
        )
        @test rp_auto.value == 1.0 - qe_ref.prob_extinct
        @test rp_auto.metadata[:se] == 0.0
        @test rp_auto.metadata[:method] == :pgf
        @test rp_auto.metadata[:n_reps] == 0
        @test rp_pgf.value == rp_auto.value
        @test rp_pgf.metadata[:se] == 0.0

        # Non-absorbing threshold uses :mc under :auto and throws under :pgf
        rp_na = evaluate_resilience(
            PersistenceResilience(; horizon = 10, threshold = 5.0), dprob_ipm;
            n_reps = 40
        )
        @test rp_na.metadata[:method] == :mc
        @test haskey(rp_na.metadata, :se)
        @test_throws ArgumentError evaluate_resilience(
            PersistenceResilience(; horizon = 10, threshold = 5.0), dprob_ipm;
            method = :pgf
        )
        @test_throws ArgumentError evaluate_resilience(
            PersistenceResilience(; horizon = 10, threshold = 1.0), sprob;
            method = :pgf
        )
        @test_throws ArgumentError evaluate_resilience(
            PersistenceResilience(; horizon = 10, threshold = 1.0), dprob_ipm;
            method = :invalid
        )

        # Demographic effective_size on IPMProblem
        ne_prop = effective_size(ProportionalEffectiveSize(0.25), prob)
        @test ne_prop.value ≈ 25.0
        @test ne_prop.source == :imposed

        ne_v = effective_size(VarianceEffectiveSize(), prob)
        ne_i = effective_size(InbreedingEffectiveSize(), prob)
        ne_l = effective_size(EigenvalueEffectiveSize(), prob)
        @test ne_v isa EffectiveSizeEstimate
        @test ne_v.source == :analytical
        @test ne_v.value > 0 && isfinite(ne_v.value)
        @test ne_i.value > 0 && isfinite(ne_i.value)
        @test ne_l.timescale == :multi_generation
    end
end
