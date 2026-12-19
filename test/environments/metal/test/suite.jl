using Distributions
using ForwardDiff
using KernelAbstractions
using Distributions: LinearAlgebra
using PureRNGs
using Metal
using MLDataDevices
using Random
using Test

const IR = PureRNGs
include(joinpath(@__DIR__, "..", "..", "..", "engine_fixture.jl"))
const METAL_GENERATORS = (
    Philox2x32,
    Philox4x32,
    Threefry2x32,
    Threefry4x32,
    ChaCha,
    Philox2x64,
    Philox4x64,
    Threefry2x64,
    Threefry4x64,
)
const METAL_FIXED_DISTRIBUTIONS = (
    (Normal{Float32}(0.5f0, 1.25f0), Float32),
    (Normal{Float64}(0.5, 1.25), Float64),
    (Uniform{Float32}(-1.0f0, 2.0f0), Float32),
    (Uniform{Float64}(-1.0, 2.0), Float64),
    (Exponential{Float32}(1.25f0), Float32),
    (Exponential{Float64}(1.25), Float64),
    (Bernoulli{Float32}(0.25f0), Bool),
    (Bernoulli{Float64}(0.25), Bool),
    (DiscreteUniform(2, 9), Int),
)
const METAL_EXPONENTIAL_GOLDEN_BLOCK = UInt64(0x00123456789abcde)
const METAL_EXPONENTIAL_GOLDEN_BIT = UInt16(61)
const METAL_EXPONENTIAL_GOLDEN_CASES = (
    (Philox2x32, (UInt32(0x01234567),), UInt32(0x79cb04)),
    (Philox4x32, (UInt32(0x01234567), UInt32(0x89abcdef)), UInt32(0x1014e4)),
    (Threefry2x32, (UInt32(0x01234567), UInt32(0x89abcdef)), UInt32(0x6a587f)),
    (
        Threefry4x32,
        (UInt32(0x01234567), UInt32(0x89abcdef), UInt32(0xfedcba98), UInt32(0x76543210)),
        UInt32(0x06bfc7),
    ),
)
const METAL_EXPONENTIAL_LATTICE_LENGTH = 1 << 23
const METAL_OFFSET_GENERATORS = (Philox4x32, Threefry2x32)
const METAL_OFFSET_BITS = (UInt16(0), UInt16(17), UInt16(31), UInt16(63))
const METAL_OFFSET_TYPES = (Float32, UInt32)
const METAL_OFFSET_LENGTH = 37

struct MetalDeviceArrayProbe{T} <: AbstractVector{T}
    data::Vector{T}
end

Base.size(array::MetalDeviceArrayProbe) = size(array.data)
Base.getindex(array::MetalDeviceArrayProbe, index::Int) = array.data[index]
Base.setindex!(array::MetalDeviceArrayProbe, value, index::Int) =
    setindex!(array.data, value, index)
MLDataDevices.get_device_type(::MetalDeviceArrayProbe) = MetalDevice
MLDataDevices.get_device(::MetalDeviceArrayProbe) = MetalDevice()

# The Metal-token normal of the bits `rng` holds, evaluated on the host.
function _metal_normal(rng, ::Type{T}) where {T}
    width = T === Float32 ? Val(23) : Val(52)
    raw = IR._extract_bits_unchecked(
        rng,
        IR._position_block(rng.position),
        rng.position.bit,
        width,
    )
    return IR._normal_from_bits(IR._METAL_BACKEND, T, raw)
end

function _check_metal_error(f)
    @test_throws ArgumentError f()
    return nothing
end

function _positioned(rng, block::UInt64, bit::UInt16)
    position =
        rng.position isa IR._Position64 ? IR._Position64(block, bit) :
        IR._Position128(block, UInt64(2), bit)
    return IR._rebuild(rng, position, rng.device)
end

function _metal_exponential_golden_rng(F, key)
    base = F(key)
    position = if base.position isa IR._Position64
        IR._Position64(METAL_EXPONENTIAL_GOLDEN_BLOCK, METAL_EXPONENTIAL_GOLDEN_BIT)
    else
        IR._Position128(METAL_EXPONENTIAL_GOLDEN_BLOCK, UInt64(0), METAL_EXPONENTIAL_GOLDEN_BIT)
    end
    return MetalDevice()(IR._rebuild(base, position, base.device))
end

@inline function _metal_exponential_ulp_error(value::Float32, raw::UInt32, scale::BigFloat)
    reference = -log(one(BigFloat) - BigFloat(2raw + 1) * scale)
    return abs(BigFloat(value) - reference) / BigFloat(eps(value))
end

function _metal_exponential_max_ulp(values::Vector{Float32})
    return setprecision(BigFloat, 160) do
        scale = ldexp(one(BigFloat), -24)
        maximum_error = zero(BigFloat)
        for (index, value) in pairs(values)
            raw = UInt32(index - 1)
            maximum_error =
                max(maximum_error, _metal_exponential_ulp_error(value, raw, scale))
        end
        maximum_error
    end
end

KernelAbstractions.@kernel function _metal_exponential_lattice_kernel!(values)
    index = KernelAbstractions.@index(Global, Linear)
    raw = UInt64(index - 1)
    @inbounds values[index] = IR._exponential_from_bits(IR._METAL_BACKEND, Float32, raw)
end

# An extension is not a submodule of its parent, so a recursive scan that starts
# at PureRNGs never reaches it. Scan each loaded extension itself.
@testset "extension ambiguities" begin
    for name in
        (:PureRNGsMetalExt, :PureRNGsDistributionsExt, :PureRNGsKernelAbstractionsExt)
        extension = Base.get_extension(IR, name)
        @testset "$name" begin
            @test isempty(Test.detect_ambiguities(extension; recursive = true))
        end
    end
end

@testset "Metal public host surface" begin
    for F in METAL_GENERATORS
        cpu_rng = F(0x816)
        rng = MetalDevice()(cpu_rng)
        @test rng.device === IR._METAL_BACKEND
        for T in (Bool, UInt32, Int32, UInt64, Int64, Float32, Float64)
            @test first(rand_next(rng, T)) === first(rand_next(cpu_rng, T))
            @test IR.rand_next(rng, T)[1] === IR.rand_next(cpu_rng, T)[1]
        end
        for T in (Float32, Float64)
            # The Metal token selects Giles' erfinv, so a host draw on a
            # Metal generator no longer equals the CPU normal on the same bits.
            @test first(randn_next(rng, T)) === _metal_normal(cpu_rng, T)
            @test isapprox(
                first(randexp_next(rng, T)),
                first(randexp_next(cpu_rng, T));
                rtol = 16eps(T),
            )
        end
        @test first(rand_next(rng, UInt16(1):UInt16(3))) ===
              first(rand_next(cpu_rng, UInt16(1):UInt16(3)))
    end
end

# Metal has no Float64 or 128-bit integer arithmetic, so those results and the
# samplers that fold Float64 weights throw before touching the device.
@testset "Metal rejects Float64, 128-bit, and weighted draws" begin
    for F in METAL_GENERATORS
        rng = MetalDevice()(F(0x817))
        for T in (Float64, ComplexF64, UInt128, Int128), count in (0, 1)
            _check_metal_error(() -> first(rand_next(rng, T, count)))
            _check_metal_error(() -> IR.rand_next(rng, T, count))
            _check_metal_error(
                () -> first(rand_next!(rng, MetalDeviceArrayProbe(Vector{T}()))),
            )
        end
        for T in (Float64, ComplexF64), count in (0, 1)
            _check_metal_error(() -> first(randn_next(rng, T, count)))
            _check_metal_error(() -> IR.randn_next(rng, T, count))
        end
        _check_metal_error(() -> first(randexp_next(rng, Float64, 1)))
        _check_metal_error(() -> IR.randexp_next!(rng, MetalDeviceArrayProbe(Float64[])))
        _check_metal_error(() -> IR.rand_next(rng, 0))
        _check_metal_error(() -> first(rand_next(rng, Int128(1):Int128(3), 1)))
        _check_metal_error(() -> first(rand_next(rng, Float64, -1)))
    end

    rng = MetalDevice()(Philox4x32(0x81a))
    _check_metal_error(() -> first(rand_next(rng, UInt32(2):UInt32(1), 1)))
    _check_metal_error(() -> first(rand_next(rng, UInt32(1):UInt32(3), -1)))
    @test_throws ArgumentError first(rand_next!(rng, UInt32[]))
    @test_throws ArgumentError first(randn_next!(rng, Float32[]))
    @test_throws ArgumentError IR.randsample(rng, UInt32[1, 2, 3], -1)

    population = MetalDeviceArrayProbe(Int32[1, 2, 3])
    weights = MetalDeviceArrayProbe(Float32[1, 2, 3])
    for count in (0, 1), replace in (true, false)
        _check_metal_error(() -> randsample(rng, population, weights, count; replace))
        _check_metal_error(() -> randsample_next(rng, population, weights, count; replace))
    end
    _check_metal_error(() -> randsample(rng, population, weights))
    _check_metal_error(
        () -> randsample_next!(rng, 1:3, ones(3), MetalDeviceArrayProbe(Int[])),
    )
    _check_metal_error(() -> randsample(rng, population, WeightTable(Float64[1, 2, 3]), 1))
    _check_metal_error(() -> WeightTable(MetalDeviceArrayProbe(Float32[1, 2, 3])))
end

@testset "Metal fixed-distribution surface" begin
    for F in METAL_GENERATORS, (distribution, result_type) in METAL_FIXED_DISTRIBUTIONS
        rng = MetalDevice()(F(0x91e))
        value = first(rand_next(rng, distribution))
        next_value, next_rng = IR.rand_next(rng, distribution)
        @test isequal(value, first(rand_next(rng, distribution)))
        @test isequal(next_value, value)
        @test isequal(IR.rand_at(rng, distribution, 1), value)
        @test next_rng.device === IR._METAL_BACKEND
        result_type === Float64 || continue
        for count in (0, 1)
            _check_metal_error(() -> first(rand_next(rng, distribution, count)))
            _check_metal_error(() -> IR.rand_next(rng, distribution, count))
        end
        destination = MetalDeviceArrayProbe(Vector{result_type}())
        _check_metal_error(() -> IR.rand_next!(rng, distribution, destination))
    end
    rng = MetalDevice()(Philox4x32(0x91f))
    dual = ForwardDiff.Dual(0.5, 1.0)
    for distribution in (
        Categorical([0.25, 0.75]),
        MixtureModel([Normal(0.0f0, 1.0f0)]),
        truncated(Normal(), 9.0, 10.0),
        Bernoulli(0.25),
        Gamma(2.0, 1.0),
        Dirichlet([0.5, 2.0]),
        Normal(dual, one(dual)),
        Gamma(dual, one(dual)),
    )
        _check_metal_error(() -> first(rand_next(rng, distribution, 1)))
    end
    destination = MetalDeviceArrayProbe(Vector{typeof(dual)}())
    _check_metal_error(() -> first(rand_next!(rng, Normal(dual, one(dual)), destination)))
    bools = MetalDeviceArrayProbe(fill(true, 4))
    _check_metal_error(() -> first(rand_next!(rng, Bernoulli(0.25), bools)))
    @test all(bools.data)
end

if Metal.functional()
    include(joinpath(@__DIR__, "..", "..", "..", "pcg4d_device.jl"))
    test_pcg4d_device(MetalDevice())
    include(joinpath(@__DIR__, "..", "..", "..", "unified_device.jl"))
    test_unified_device(Philox4x32(25) |> MetalDevice())
    @testset "Metal normalizes tiny concentrations" begin
        cpu_rng = Philox4x32(123)
        rng = MetalDevice()(cpu_rng)
        for d in (Beta(1.0f-40, 2.0f-40), Dirichlet(Float32[1.0f-40, 2.0f-40, 3.0f-40]))
            values, next_rng = rand_next(rng, d, 3)
            expected, expected_next = rand_next(cpu_rng, d, 3)
            @test Array(values) == expected
            @test next_rng.position == expected_next.position
        end
    end
    @testset "Metal accepts views of host Dirichlet concentrations" begin
        rng = MetalDevice()(Philox4x32(57, 5))
        alpha = view(Float32[0.3, 0, 2.0], 1:2:3)
        for dims in ((), (3,))
            actual, next_rng = rand_next(rng, Dirichlet(alpha), dims...)
            expected, expected_next = rand_next(rng, Dirichlet(collect(alpha)), dims...)
            @test actual isa Metal.MtlArray
            @test Array(actual) == Array(expected)
            @test next_rng == expected_next
        end
        @test Array(rand_at(rng, Dirichlet(alpha), 2)) ==
              Array(rand_at(rng, Dirichlet(collect(alpha)), 2))
    end
    @testset "Metal served primitive smoke" begin
        served = (
            Bool,
            UInt8,
            Int8,
            UInt16,
            Int16,
            UInt32,
            Int32,
            UInt64,
            Int64,
            Float16,
            Float32,
            ComplexF16,
            ComplexF32,
            Char,
        )
        for F in METAL_GENERATORS, T in served
            cpu_rng = F(0x81b)
            rng = MetalDevice()(cpu_rng)
            values, next_rng = IR.rand_next(rng, T, 17)
            expected, expected_next = IR.rand_next(cpu_rng, T, 17)
            @test values isa Metal.MtlArray{T,1}
            @test Array(values) == expected
            @test next_rng.position == expected_next.position
        end

        for F in METAL_GENERATORS, T in (Float16, Float32, ComplexF32)
            cpu_rng = F(0x81c)
            rng = MetalDevice()(cpu_rng)
            values, next_rng = IR.randn_next(rng, T, 17)
            repeated, repeat_next = IR.randn_next(rng, T, 17)
            _, expected_next = IR.randn_next(cpu_rng, T, 17)
            @test values isa Metal.MtlArray{T,1}
            @test Array(values) == Array(repeated)
            @test next_rng.position == repeat_next.position == expected_next.position
        end
    end

    @testset "Metal Gamma scaling and large-shape gradients" begin
        cpu_rng = Philox4x32(2)
        for d in (Gamma(0.006f0, 1.0f30), InverseGamma(0.006f0, 1.0f-30))
            values, next_rng = rand_next(MetalDevice()(cpu_rng), d, 1)
            value = only(Array(values))
            expected, after = rand_next(cpu_rng, d)
            @test 0.0f0 < value < Inf32
            @test value ≈ expected rtol = 1.0f-4
            @test next_rng.position == after.position
        end
        d = Gamma(ForwardDiff.Dual(0.006f0, 1.0f0), 1.0f30)
        value = only(Array(first(rand_next(MetalDevice()(cpu_rng), d, 1))))
        @test ForwardDiff.partials(value, 1) ≈
              ForwardDiff.partials(first(rand_next(cpu_rng, d)), 1) rtol = 1.0f-4
        for seed in (1, 3)
            rng = Philox4x32(seed)
            d = Gamma(ForwardDiff.Dual(1.0f8, 1.0f0))
            value = only(Array(first(rand_next(MetalDevice()(rng), d, 1))))
            @test ForwardDiff.partials(value, 1) ≈
                  ForwardDiff.partials(first(rand_next(rng, d)), 1) rtol = 2eps(Float32)
        end
    end

    @testset "Metal truncated intervals retain both sides" begin
        rng = MetalDevice()(Philox4x32(42, 17))
        # A Metal binding still supports Float64 draws on the host.
        for d in
            (truncated(Normal(), 0.0, 1e-20), truncated(Normal(-1e40, 1.0); lower = 0.0))
            @test first(rand_next(rng, d)) == rand_at(Philox4x32(42, 17), d, 1)
        end
        n = 16_384
        for hi in (1.2f-38, 2.4f-38)
            # At this distance the quadratic change in log density is below
            # Float32 resolution. Test both envelopes against the exponential.
            d = truncated(Normal(-3.0f38, 2.0f0), 0.0f0, hi)
            x = Array(first(rand_next(rng, d, n)))
            w = Float64(hi) * Float64(3.0f38) / 4
            p = expm1(-w / 2) / expm1(-w)
            @test all(insupport.(Ref(d), x))
            @test abs(count(<(hi / 2), x) / n - p) < 6sqrt(p * (1 - p) / n)
        end
        lo = 1.5f0
        d = truncated(Rayleigh(1.0f0), lo, nextfloat(lo))
        x = Array(first(rand_next(rng, d, n)))
        @test abs(count(==(nextfloat(lo)), x) / n - 0.5) < 3 / sqrt(n)

        # The scale is normal, but one third of the outputs are subnormal.
        d = truncated(Exponential(ldexp(1.0f0, -102)), 0.0f0, 3floatmin(Float32))
        x = Array(first(rand_next(rng, d, n)))
        @test all(>(0.0f0), x)

        lo, hi = 1.2f-39, 1.8f-39
        for base in (
            Normal(0.0f0, 1.3f-39),
            LogNormal(-89.4f0, 0.4f0),
            Exponential(1.0f0),
            Laplace(0.0f0, 1.0f0),
            Pareto(1.0f0, lo),
            Rayleigh(1.0f0),
            Rayleigh(1.3f-39),
        )
            d = truncated(base, lo, hi)
            x = Array(first(rand_next(rng, d, n)))
            ref = first(rand_next(Philox4x32(42, 17), d, n))
            @test all(insupport.(Ref(d), x))
            @test count(>(1.5f-39), x) ≈ count(>(1.5f-39), ref) atol = 2
        end
    end

    # Uniform-based draws equal the CPU draws. Transforms evaluate Metal's own
    # log and erfinv, and a Gamma acceptance can flip where they round, so
    # nearly all transformed values match.
    @testset "Metal ranges, sampling, and distributions track the CPU" begin
        near(x, y) = isapprox(x, y; rtol = 1.0f-4, atol = 1.0f-6)
        for F in (Philox4x32, Threefry2x64, ChaCha)
            cpu_rng = F(0x81d, 5)
            rng = MetalDevice()(cpu_rng)
            for range in (Int32(-3):Int32(9), UInt64(1):(UInt64(10)^12))
                values, next_rng = IR.rand_next(rng, range, 1000)
                expected, expected_next = IR.rand_next(cpu_rng, range, 1000)
                @test values isa Metal.MtlArray
                @test Array(values) == expected
                @test next_rng.position == expected_next.position
            end
            population = Float32.(1:100)
            for replace in (true, false)
                @test Array(randsample(rng, Metal.MtlArray(population), 50; replace)) ==
                      randsample(cpu_rng, population, 50; replace)
            end
            @test Array(randsample(rng, 1:100, 50)) == randsample(cpu_rng, 1:100, 50)
            for d in (
                Normal(1.0f0, 2.0f0),
                Logistic(0.0f0, 1.0f0),
                Laplace(0.0f0, 1.0f0),
                Bernoulli(0.3f0),
                DiscreteUniform(1, 6),
                Gamma(2.5f0, 1.0f0),
                Gamma(0.3f0, 2.0f0),
                truncated(Normal(0.0f0, 1.0f0), 9.0f0, 10.0f0),
                truncated(LogNormal(0.0f0, 1.0f0), 0.0f0, 1.0f-4),
                truncated(Exponential(1.0f0), 1000.0f0, 1001.0f0),
                truncated(Laplace(0.0f0, 1.0f0), -0.15f0, 0.02f0),
                truncated(Pareto(2.0f0, 1.0f0), 2.0f0, 2.01f0),
                truncated(Rayleigh(1.0f0), 30.0f0, 30.1f0),
                Beta(0.5f0, 0.7f0),
                TDist(3.0f0),
            )
                values, next_rng = IR.rand_next(rng, d, 1000)
                expected, expected_next = IR.rand_next(cpu_rng, d, 1000)
                @test values isa Metal.MtlArray
                @test count(near.(Array(values), expected)) >= 998
                @test next_rng.position == expected_next.position
            end
            dual = ForwardDiff.Dual(2.5f0, 1.0f0)
            for d in (Normal(dual, 1.0f0), Gamma(dual, 1.0f0))
                values = Array(first(rand_next(rng, d, 1000)))
                expected = first(rand_next(cpu_rng, d, 1000))
                @test count(
                    near.(ForwardDiff.value.(values), ForwardDiff.value.(expected)),
                ) >= 998
                @test count(
                    near.(
                        ForwardDiff.partials.(values, 1),
                        ForwardDiff.partials.(expected, 1),
                    ),
                ) >= 998
            end
            for d in (
                Dirichlet(Float32[0.3, 2, 5]),
                MvNormal(Float32[1, 2], Float32[2 0.5; 0.5 1]),
            )
                values, next_rng = IR.rand_next(rng, d, 100)
                expected, expected_next = IR.rand_next(cpu_rng, d, 100)
                @test values isa Metal.MtlArray{Float32,2}
                @test count(near.(Array(values), expected)) >= 0.998 * length(expected)
                @test next_rng.position == expected_next.position
            end
            d = Dirichlet(ForwardDiff.Dual.(Float32[0.3, 2, 5], 1.0f0))
            values, expected =
                Array(first(rand_next(rng, d, 100))), first(rand_next(cpu_rng, d, 100))
            for part in (ForwardDiff.value, x -> ForwardDiff.partials(x, 1))
                @test count(near.(part.(values), part.(expected))) >=
                      0.998 * length(expected)
            end
        end
    end

    # Every column of a device MvNormal draw is the factor times that column's
    # normals plus the mean, however many columns the draw has.
    @testset "Metal MvNormal draws transform their own normals" begin
        μ = Float32[0.5, -1.0, 2.0]
        Σ = Float32[2.0 0.3 0.1; 0.3 1.0 0.2; 0.1 0.2 1.5]
        L = LinearAlgebra.cholesky(Σ).L
        rng = MetalDevice()(Philox4x32(0xde71ce, 37))
        z = Array(first(randn_next(rng, Float32, 3, 2049)))
        values = Array(first(rand_next(rng, MvNormal(μ, Σ), 2049)))
        @test values ≈ L * z .+ μ rtol = 1.0f-5
        @test values == Array(first(rand_next(rng, MvNormal(μ, Σ), 2049)))
    end

    @testset "Metal permutations equal the CPU permutations" begin
        for F in (Philox4x32, ChaCha), n in (0, 1, 1000)
            cpu_rng = F(0x81e, 3)
            rng = MetalDevice()(cpu_rng)
            permutation, next_rng = randperm_next(rng, n)
            expected, expected_next = randperm_next(cpu_rng, n)
            @test permutation isa Metal.MtlArray{Int,1}
            @test Array(permutation) == expected
            @test next_rng.position == expected_next.position
            @test Array(first(randcycle_next(rng, n))) == first(randcycle_next(cpu_rng, n))
            values = Float32.(1:n)
            @test Array(first(shuffle_next(rng, Metal.MtlArray(values)))) ==
                  first(shuffle_next(cpu_rng, values))
        end
        # Equal keys are resolved on the device as on the CPU, whatever order
        # the device sort leaves them in.
        keys = first(rand_next(Philox4x32(0x81f), UInt64(1):UInt64(300), 20_000))
        host = sortperm(keys)
        IR._resolve_key_ties!(host, keys, Philox4x32(0x81f))
        device = Metal.MtlArray(sortperm(collect(zip(keys, length(keys):-1:1))))
        IR._resolve_key_ties!(
            device,
            Metal.MtlArray(keys),
            MetalDevice()(Philox4x32(0x81f)),
        )
        @test Array(device) == host
    end

    @testset "Metal Float32 exponential" begin
        for (F, key, raw) in METAL_EXPONENTIAL_GOLDEN_CASES
            rng = _metal_exponential_golden_rng(F, key)
            block = IR._position_block(rng.position)
            extracted = IR._extract_bits_unchecked(rng, block, rng.position.bit, Val(23))
            @test extracted == UInt64(raw)

            device_values, next_rng = IR.randexp_next(rng, Float32, 1)
            value = only(Array(device_values))
            scale = setprecision(BigFloat, 160) do
                ldexp(one(BigFloat), -24)
            end
            @test device_values isa Metal.MtlArray{Float32,1}
            @test next_rng.position ==
                  IR._advance_position_unchecked(rng, UInt64(23), UInt64(0))
            @test setprecision(BigFloat, 160) do
                _metal_exponential_ulp_error(value, raw, scale) <= BigFloat(3)
            end
        end

        device_lattice = Metal.MtlArray{Float32}(undef, METAL_EXPONENTIAL_LATTICE_LENGTH)
        backend = KernelAbstractions.get_backend(device_lattice)
        _metal_exponential_lattice_kernel!(backend)(
            device_lattice;
            ndrange = METAL_EXPONENTIAL_LATTICE_LENGTH,
        )
        KernelAbstractions.synchronize(backend)
        lattice = Array(device_lattice)

        @test isfinite(last(lattice))
        @test all(isfinite, lattice)
        @test all(value -> value > zero(Float32), lattice)
        @test issorted(lattice)
        @test setprecision(BigFloat, 160) do
            scale = ldexp(one(BigFloat), -24)
            _metal_exponential_ulp_error(last(lattice), UInt32(0x7fffff), scale) <=
            BigFloat(3)
        end
        maximum_ulp = _metal_exponential_max_ulp(lattice)
        @test maximum_ulp <= BigFloat(3)
    end

    @testset "Metal mid-stream fill parity" begin
        for F in METAL_OFFSET_GENERATORS
            for bit in METAL_OFFSET_BITS, T in METAL_OFFSET_TYPES
                cpu_rng = _positioned(F(0x5150), UInt64(9), bit)
                rng = MetalDevice()(cpu_rng)
                expected, expected_next = IR.rand_next(cpu_rng, T, METAL_OFFSET_LENGTH)
                values, next_rng = IR.rand_next(rng, T, METAL_OFFSET_LENGTH)
                @test Array(values) == expected
                @test next_rng.position == expected_next.position
            end

            # Metal evaluates the Giles tail branch with its own Float32 log, so
            # the normals carry the same 3 ulp budget as the Metal exponential.
            cpu_rng = _positioned(F(0x5151), UInt64(9), UInt16(17))
            rng = MetalDevice()(cpu_rng)
            expected = Vector{Float32}(undef, METAL_OFFSET_LENGTH)
            cursor = cpu_rng
            for index in eachindex(expected)
                expected[index] = _metal_normal(cursor, Float32)
                _, cursor = IR.randn_next(cursor, Float32)
            end
            expected_next = cursor
            values, next_rng = IR.randn_next(rng, Float32, METAL_OFFSET_LENGTH)
            host = Array(values)
            @test all(
                index -> abs(host[index] - expected[index]) <= 3 * eps(expected[index]),
                eachindex(expected),
            )
            @test next_rng.position == expected_next.position
        end
    end

    # The checks key on the backend token, so an engine outside the built-in
    # generators meets Metal's limits before any kernel compiles.
    @testset "an external engine bound to Metal meets Metal's limits" begin
        rng = MetalDevice()(Philox4x32(0x3e7a1))
        engine = WrappedEngine(rng)
        values, next = rand_next(engine, Normal(0.5f0, 2.0f0), 257)
        @test (Array(values), next.inner) == (
            Array(first(rand_next(rng, Normal(0.5f0, 2.0f0), 257))),
            last(rand_next(rng, Normal(0.5f0, 2.0f0), 257)),
        )
        @test_throws ArgumentError rand_next(engine, Normal(0.5, 2.0), 257)
        @test_throws ArgumentError randn_next(engine, Float64, 257)
    end
else
    @info "Metal hardware unavailable; served device execution was not run"
end
