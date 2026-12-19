@testset "Mixture draws consume one label then one child" begin
    # The first label ends at a block boundary. All eight proposals reject
    # for the singleton below, so its child must see the same start in a fill.
    rng = Philox4x32(216418, 75)
    normals = [Normal(-1.0, 1.0), Normal(1.0, 1.0)]
    mix = MixtureModel(normals, [0.35, 0.65])
    singleton = MixtureModel([truncated(Normal(), 0.0, 1.01)])
    for d in (mix, MixtureModel([Gamma(0.3f0), Gamma(4.0f0)], [0.0, 1.0]), singleton)
        values, after = @inferred rand_next(rng, d, 4, 17)
        current = rng
        for i in eachindex(values)
            label, next = rand_next(current, d.prior)
            x, current = rand_next(next, Distributions.component(d, label))
            @test values[i] === x === rand_at(rng, d, i)
        end
        @test after === current
        @test (@inferred rand_next(rng, d))[1] === first(values)
    end
    # Both starts exhaust all eight candidates. Truncating the bit position
    # to 64 bits would send both draws to the same retry stream.
    wide = Philox4x32(216418, (UInt128(1) << 64) + 75)
    @test rand_at(rng, singleton, 1) != rand_at(wide, singleton, 1)
    @test first(rand_next(wide, singleton, 1))[1] === rand_at(wide, singleton, 1)
    weights = probs(mix)
    values, after = randset!!(rng, mix, weights)
    @test (values, after) == rand_next(rng, mix, 2)
    @test weights == [0.35, 0.65]
    @test_throws ArgumentError rand_next!(rng, mix, weights)

    weights .= 0
    last = _terminal_rng(Philox2x32, 1)
    @test_throws ArgumentError rand_next(last, mix)
    @test_throws ArgumentError rand_at(last, mix, 1)
    weights .= (1.0, 0.0)
    normals[2] = Normal(NaN, 1.0)
    dest = fill(2.0, 4)
    @test_throws ArgumentError rand_next!(rng, mix, dest)
    @test all(==(2.0), dest)
end

@testset "Truncation samples conditional mass" begin
    rng = Threefry4x32(83, 37)
    n = 16_384
    normal = Normal()
    for (lo, hi, point) in (
        (0.0, 0.1, 0.04),
        (9.0, 10.0, 9.1),
        (9.0, 9.1, 9.05),
        (0.0, Inf, 0.5),
        (-0.1, 2.5, 0.75),
    )
        p = (ccdf(normal, point) - ccdf(normal, hi)) / (ccdf(normal, lo) - ccdf(normal, hi))
        d = truncated(Normal(3.0, 2.0), 3 + 2lo, 3 + 2hi)
        x, _ = rand_next(rng, d, n)
        @test all(insupport.(Ref(d), x))
        @test abs(count(>(3 + 2point), x) / n - p) < 6sqrt(p * (1 - p) / n)
    end
    right = first(rand_next(rng, truncated(normal, 9.0, 10.0), n))
    left = first(rand_next(rng, truncated(normal, -10.0, -9.0), n))
    @test left == -right
    tiny = truncated(Normal(-1.0f12, 1.0f0), 0.0f0, 0.1f0)
    @test mean(first(rand_next(rng, tiny, n))) ≈ 1.0f-12 rtol = 6 / sqrt(n)
    @test first(rand_next(rng, truncated(Normal(20.0f0, 2.0f-38); lower = 0.0f0))) == 20.0f0
    m = floatmax(Float32)
    wide = truncated(Normal(-m, m), -m, eps(m) / 2)
    @test first(rand_next(rng, wide)) < 0
    @test first(rand_next(rng, truncated(Normal(2.0, 0.0), 2.0, 2.0))) == 2.0
    @test_throws ArgumentError rand_next(rng, truncated(normal, 1.0, 1.0))
end

@testset "Conditional draws in narrow and remote intervals" begin
    rng = Philox4x32(73, 7)
    n = 16_384
    # Independent probabilities use the change in log survival from the bound.
    p = expm1(-0.2) / expm1(-0.5)
    t = nextfloat(0.0)
    for (d, point, probability) in (
        (truncated(Exponential(2.0), 2000.0, 2001.0), 2000.4, p),
        (truncated(Laplace(), -1001.0, -1000.0), -1000.2, 1 - expm1(-0.2) / expm1(-1.0)),
        (truncated(Laplace(), -0.5, 1.0), 0.0, expm1(-0.5) / (expm1(-0.5) + expm1(-1.0))),
        (truncated(Pareto(2.0), 1e100, 2e100), 1.5e100, (1 - 1 / 1.5^2) / 0.75),
        (
            truncated(Rayleigh(1.0), 100.0, 100.01),
            100.002,
            expm1(-0.200002) / expm1(-1.00005),
        ),
        (
            truncated(LogNormal(), exp(9.0), exp(10.0)),
            exp(9.1),
            1 -
            (ccdf(Normal(), 9.1) - ccdf(Normal(), 10.0)) /
            (ccdf(Normal(), 9.0) - ccdf(Normal(), 10.0)),
        ),
        (truncated(LogNormal(), 1e100, 1.000000000001e100), 1.0000000000005e100, 0.5),
        (truncated(Rayleigh(1.0f19), 0.0f0, 1.0f-18), 5.0f-19, 0.25),
        (truncated(Exponential(1.0f19), 0.0f0, 1.0f-18), 5.0f-19, 0.5),
        (truncated(Rayleigh(2.0f0), 1.0f0, nextfloat(1.0f0)), nextfloat(1.0f0), 0.5),
        (truncated(Rayleigh(t), t, 2t), 2t, expm1(-0.625) / expm1(-1.5)),
    )
        values, _ = rand_next(rng, d, n)
        @test all(insupport.(Ref(d), values))
        @test first(values) === first(rand_next(rng, d))
        @test abs(count(<(point), values) / n - probability) <
              6sqrt(probability * (1 - probability) / n)
    end
    # The first two Float32 bins contain most of this one-sided tail.
    d = LogNormal(6.907745f0, 1.0f-6)
    lo = 1000.0f0
    point = nextfloat(lo, 2)
    edge = (Float64(point) + prevfloat(point)) / 2
    ref = LogNormal(Float64(d.μ), Float64(d.σ))
    probability = 1 - ccdf(ref, edge) / ccdf(ref, Float64(lo))
    values, _ = rand_next(rng, truncated(d; lower = lo), n)
    @test abs(count(<(point), values) / n - probability) <
          6sqrt(probability * (1 - probability) / n)
    point_mass = truncated(LogNormal(1.0f0, 0.0f0), 2.71828182, 2.71828184)
    @test first(rand_next(rng, point_mass)) == exp(1.0)
    # A rounded logarithm can shift the center by several standard deviations.
    for (lo, μ) in ((1.0, 1e-16), (1000.0, log(1000.0)))
        hi = nextfloat(lo)
        σ = 1e-16
        x, _ = rand_next(rng, truncated(LogNormal(μ, σ), lo, hi), n)
        tail(t) = ccdf(Normal(), Float64((log(big(t)) - μ) / σ))
        midpoint = (big(lo) + hi) / 2
        p = (tail(midpoint) - tail(hi)) / (tail(lo) - tail(hi))
        @test abs(count(==(hi), x) / n - p) < 6sqrt(p * (1 - p) / n)
    end
end

@testset "Mixture and truncated fills preserve addresses across chunks" begin
    rng = Philox4x32(71, 23)
    cut = truncated(Normal(0.0f0, 1.0f0); upper = 0.01f0)
    mix = MixtureModel([Normal(-1.0f0, 1.0f0), Normal(1.0f0, 1.0f0)], [0.35, 0.65])
    for (d, bits) in ((cut, 16 * 23), (mix, 53 + 23))
        values, after = rand_next(rng, d, 16384)
        dest = similar(values)
        _, from_zero = rand_next!(rng, d, ZeroBasedVector(dest))
        @test (dest, from_zero) == (values, after)
        fill!(dest, NaN)
        _, middle = rand_next!(rng, d, view(dest, 1:51))
        _, final = rand_next!(middle, d, view(dest, 52:length(dest)); threaded = true)
        @test (dest, final) == (values, after)
        @test values[52] === rand_at(rng, d, 52) === first(rand_next(middle, d))
        @test rngposition(after) == 23 + length(values) * bits
        last = _terminal_rng(Philox2x32, bits)
        pair = fill(3.0f0, 2)
        @test_throws StreamExhausted rand_next!(last, d, pair)
        @test pair == fill(3.0f0, 2)
    end
end
