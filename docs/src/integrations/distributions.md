# Distributions

Load Distributions 0.25.126 or later in the 0.25 series to use these immutable draws.

```julia
using PureRNGs, Random, Distributions

rng = Philox4x32(123456)
distribution = LogNormal(2.0, 0.5)
values, rng = rand_next(rng, distribution, 1024)

buffer = similar(values)
_, rng = rand_next!(rng, distribution, buffer)
x = rand_at(rng, distribution, 1)
```

## Direct immutable methods

Supported fixed-work distributions are `Normal`, `Uniform`, `Exponential`,
`LogNormal`, `Weibull`, `Rayleigh`, `Laplace`, `Logistic`, `Gumbel`, `Pareto`,
`Frechet`, `Cauchy`, `TriangularDist`, `Bernoulli`, and `DiscreteUniform`.

The continuous distributions and Bernoulli require `Float32` or `Float64` parameters.
Bernoulli returns `Bool`. DiscreteUniform returns `Int`.
Other destinations must match the distribution's result type.

Each distribution supports scalar, addressed, allocating, and destination-fill draws.
Every sampling form also has a continuation form where applicable.

Parameters must be finite. Normal and LogNormal permit zero scale.
Uniform requires increasing bounds with a finite difference.
Exponential and Rayleigh require positive scale. Weibull requires positive shape
and scale. Laplace requires a positive scale. Bernoulli requires a probability
in `[0, 1]`.
Logistic, Gumbel, and Cauchy require positive scales. Pareto and Frechet require
positive shapes and scales. TriangularDist requires `a ≤ c ≤ b` and a finite
width `b-a`; endpoint modes and `a == b == c` are supported.

The fixed transforms and their spans per result are:

| Distribution | Transform | Bits |
| --- | --- | --- |
| `LogNormal(μ, σ)` | `exp(fma(σ, z, μ))`, with normal `z` | 23 (`Float32`) / 52 (`Float64`) |
| `Weibull(α, θ)` | `θ * x^inv(α)`, with exponential `x` | 23 / 52 |
| `Rayleigh(σ)` | `σ * sqrt(T(2) * x)`, with exponential `x` | 23 / 52 |
| `Laplace(μ, θ)` | `fma(ifelse(b, θ, -θ), x, μ)`, with exponential `x` and Boolean `b` | 24 / 53 |
| `Logistic(μ, θ)` | `fma(θ, log(u)-log1p(-u), μ)` | 23 / 52 |
| `Cauchy(μ, σ)` | `fma(σ, tanpi(u-T(0.5)), μ)` | 23 / 52 |
| `Gumbel(μ, θ)` | `fma(-θ, log(e), μ)` | 23 / 52 |
| `Frechet(α, θ)` | `θ * e^(-inv(α))` | 23 / 52 |
| `Pareto(α, θ)` | `θ * exp(x/α)`, with exponential `x` | 23 / 52 |
| `TriangularDist(a, b, c)` | Piecewise inverse CDF | 24 / 53 |

Here `u` uses the same open midpoint grid as normal draws, before the normal
transform. It never equals zero or one. Gumbel and Frechet use `e = -log(1-u)`
with the generator's exponential backend transform, or native compiled math
under Reactant. This avoids singular input endpoints without retries.
TriangularDist uses an ordinary uniform draw and a normalized inverse CDF that
avoids products of interval widths. Even a point mass consumes its full span.

| Precision | Normal cap | Normal mass beyond it | Exponential cap | Mass beyond it |
| --- | --- | --- | --- | --- |
| `Float32` | ±5.2947 | 1.19e-7 (2^-23) | 16.6355 | 5.96e-8 (2^-24) |
| `Float64` | ±8.2095 | 2.22e-16 (2^-52) | 36.7368 | 1.11e-16 (2^-53) |

Exponential draws are strictly positive: the smallest is 5.96e-8 for `Float32`
and 1.11e-16 for `Float64`. For comparison, Base's ziggurat `randn` reaches
13.708 and `randexp` reaches 44.434.

`Float32` normals stop at 5.29 sigma and drop one draw in 8.4 million, so
tail-sensitive `Float32` work should draw `Float64` and convert.

The fixed transforms above inherit these bounds from their inputs.
`Bernoulli(p)` realizes `ceil(p * 2^w) / 2^w` with `w` equal to 24 or 53, so probabilities below `2^-w` round up to `2^-w`. Use `Float64` parameters for `p` below about `1e-7`.
`Categorical` shares the weighted sampling resolution described in [Sampling](@ref).

```julia
distribution = Logistic(0.0, 1.0)
values, rng = rand_next(rng, distribution, 128)
_, rng = rand_next!(rng, distribution, values)
```

`LogNormal(μ, 0)` still consumes its normal span. Valid transforms may
underflow or overflow under IEEE arithmetic; PureRNGs neither clips values nor
retries a draw. The exact random bits, order, and continuation agree within an
execution site, while transcendental transforms may differ between CPU, CUDA,
and compiled execution.

CUDA supports these eager methods. AMDGPU provides preview paths for them.
For device execution on Metal, use the `Float32` parameter forms or
`DiscreteUniform`. See [Devices](@ref) for device-wide constraints.
Reactant supports scalar `rand_next` and `rand_at` for the fixed forms listed
here, using native compiled arithmetic. See [Differentiation and compilation](@ref)
for the compiled and parameter-gradient scopes.

## Categorical

`Categorical` draws return `Int` labels in `1:length(p)`. They use the raw
probability values as weights over those labels and the same 53-bit `Float64`
weighted mapping as `randsample`; there is no extra normalization or alias
table. The probabilities must convert to finite, nonnegative `Float64` values
with a finite, positive cumulative total. CUDA's parallel preparation can change
rounding and selected categories compared with the CPU, as described in [Supply weights](@ref).

```julia
rng = Philox4x32(123456)
distribution = Categorical([0.1, 0.7, 0.2])
labels, rng = rand_next(rng, distribution, 1024)

buffer = similar(labels)
_, rng = rand_next!(rng, distribution, buffer)
label = rand_at(rng, distribution, 1)
```

Scalar and addressed Categorical calls validate their weights on the CPU and
accept only CPU-backed or device-agnostic probabilities. Small populations use
an allocation-free scan; larger populations build a cumulative table. Both
observe changed probabilities on the next call. Batch and
destination-fill calls prepare once per call: CPU accepts CPU-backed or
device-agnostic probabilities, while a GPU requires probabilities on the
matching device. A mismatch throws `ArgumentError` rather than copying data.
Categorical is not a Reactant carrier operation and adds no AD support. Metal rejects
device-executing allocation and fills, since the cumulative table is Float64.

## Truncated distributions

Use `truncated` with `Normal`, `LogNormal`, `Exponential`, `Laplace`, `Pareto`, or
`Rayleigh`. Supply one bound or both. The result uses the wrapper's parameter
precision, which can widen to `Float64` when you supply `Float64` bounds.

```julia
using PureRNGs, Distributions

rng = Philox4x32(42)
narrow = truncated(Normal(), 0.0, 0.1)
tail = truncated(Exponential(), 1000.0, 1001.0)
values, rng = rand_next(rng, narrow, 1024)
_, rng = rand_next!(rng, tail, values)
x = rand_at(rng, truncated(LogNormal(); upper = 0.01), 7)
```

The draw follows the base law conditional on the interval. The interval must
contain positive probability. A zero-scale Normal or LogNormal requires its
point mass inside the interval. Results can round to either endpoint.

For Normal and LogNormal, short intervals use a uniform proposal inside
the bounds. Wider intervals use a normal proposal across the center or an
exponential proposal measured from the nearer tail bound. LogNormal uses
the same rules in log space. This lets you sample a standard normal on
`[9, 10]` even though an ordinary normal draw cannot reach 9.

Each result reserves eight pairs of open uniforms, 368 bits for `Float32`
or 832 bits for `Float64`. If all eight proposals fail, the draw continues on
a child stream keyed by its starting position. Retries leave later draws in place.

Exponential, Laplace, Pareto, and Rayleigh invert the probability relative
to the interval bounds. Each draw uses one open uniform, 23 or 52 bits.
This avoids subtracting two CDF values that have both rounded to one.

!!! warning "Check the density when scoring tail samples"
    Distributions computes the normalizing constant separately. In version
    0.25.136, `logpdf(tail, 1000.5)` in the example above returns `Inf`.
    The conditional log density is `-0.5 - log(-expm1(-1.0)) ≈ -0.041325`.
    Verify the density before using extreme truncations for importance sampling.

Use `Float32` or `Float64` on CPU and CUDA. For Metal, call `rand_next` or
`rand_next!` from the host with `Float32` parameters and bounds. Preparation
of a truncated LogNormal uses `Float64`, which Metal kernels cannot execute.
Scalar and addressed calls on the host support both precisions.
These methods have no Reactant or parameter-gradient support.

## Mixtures

Construct a `MixtureModel` from a vector of one concrete continuous
univariate type. Supported components include the fixed transforms above,
the univariate Gamma family, and the truncated distributions listed here.
The component determines the result precision, even with `Float64` weights.

```julia
using PureRNGs, Distributions

rng = Philox4x32(42)
mix = MixtureModel([Normal(-1.0, 1.0), Normal(1.0, 1.0)], [0.35, 0.65])
x, next_rng = rand_next(rng, mix)
values, after = rand_next(rng, mix, 1024)
@assert x == first(values) == rand_at(rng, mix, 1)
buffer = similar(values)
_, continued = rand_next!(rng, mix, buffer; threaded = true)
@assert buffer == values && continued == after
```

Each draw spends 53 bits on one categorical label, then draws from the
selected component. The return value is the sample. In this example,
`logpdf(mix, x)` scores the marginal density. For truncated components,
check each component's density as described above. All components consume
the same span and must have valid parameters, even at zero weight.

Scalar and addressed draws require host-readable probabilities. CPU and CUDA
fills accept host probabilities. CUDA also accepts probabilities on the
matching device. A fill prepares the components and cumulative weights once.
Two components with a standard host weight vector pass by value. Larger
mixtures transfer the prepared tables once per call when needed. The device
selects each label and draws its sample in the same kernel.
Use a destination that shares no storage with the components or probabilities.

Mixtures of different families, abstract component vectors, discrete or
multivariate components, and nested mixtures are outside this interface.
Metal lacks the required `Float64` weight arithmetic. These methods have
no Reactant or parameter-gradient support.

## MvNormal

Fill destinations must not share storage with the mean, covariance, or its factor.
Destination rows, mean entries, and diagonal covariance entries match by position.

An `MvNormal` draw applies Distributions' own map, `μ + L z`, to the next `length(d)` standard normal draws, where `L` is the covariance's lower factor.
A batch fills one column per draw. On a given backend, a batch and chained single draws use the same standard normal sequence and reach the same continuation.
For a dense covariance, the matrix and vector kernels can round `μ + L z` differently.

```julia
rng = Philox4x32(123456)
distribution = MvNormal([1.0, -2.0], [2.0 0.3; 0.3 1.0])
point, rng = rand_next(rng, distribution)
cloud, rng = rand_next(rng, distribution, 1000)
seventh = rand_at(rng, distribution, 7)
```

`PDMat`, diagonal, and scalar covariances support eager draws on CPU, CUDA, and Metal, subject to the backend's element-type limits.
AMDGPU is a [preview backend](@ref "Devices").
Sparse `PDSparseMat` covariances support allocating and in-place CPU draws.
A device draw moves the covariance's factor to the device once per call and applies it there.
Gradients with respect to `μ` and the covariance are pathwise with Enzyme, Mooncake, and ForwardDiff.

## Gamma and its family

`Gamma`, `Chisq`, `InverseGamma`, `Beta`, `TDist`, and `Dirichlet` draws use the rejection sampler of Marsaglia and Tsang (2000) with a fixed stream span.
Each Gamma draw reserves one boost uniform and eight candidates, each a normal and an open uniform, and takes the first candidate the test accepts.
If all eight reject, which happens about once in 3·10¹⁰ draws at shape 1 and far less often at larger shapes, the draw continues the same test on a child stream keyed by its position.
The fallback preserves the rejection rule, and the parent stream advances by the same 17 normal widths either way.
Shapes below one draw `Gamma(shape + 1)` and multiply by `u^(1/shape)` from the boost uniform.

```julia
rng = Philox4x32(123456)
waits, rng = rand_next(rng, Gamma(2.5, 2.0), 1024)
proportion = rand_at(rng, Beta(0.3, 0.4), 7)
mixture, rng = rand_next(rng, Dirichlet([0.3, 1.0, 2.5]))
```

`Chisq(ν)` is `Gamma(ν/2, 2)`, and `InverseGamma(α, θ)` is `θ` over a `Gamma(α)` draw.
When a tiny shape makes the standard draw subnormal or zero, a log-space repair preserves representable scaled results.
It rereads the same bits and leaves parent advancement unchanged.
`Beta` and `Dirichlet` normalize log-Gamma draws in consecutive spans.
When tiny positive shapes overflow those logs, a scaled comparison reuses the same bits to avoid subtracting infinities.
Results can round to zero or one. Dirichlet columns remain normalized, and the parent span stays unchanged.

A Dirichlet fill destination must not share storage with its concentration vector.
Concentrations and destination rows match by position, including on offset axes.
Host concentration arrays transfer to the generator's backend when needed.
Concentrations already on that backend stay there, including device views.
Concentrations on another backend are rejected rather than copied through the CPU.
`TDist(ν)` divides a normal by the square root of a following chi-square over `ν`.
Every member runs on the CPU, CUDA, AMDGPU, and, with `Float32` parameters, Metal; a 2^26 `Gamma` fill takes about 6.7 ms on an A100.
CUDA `Dirichlet` fills use one work item per column when enough columns fill the kernel's resident blocks.
Smaller column batches and the other device backends fill components in parallel, then normalize each column in component order.
Under Reactant the scalar members have scalar, continuation, and addressed forms: a compiled draw evaluates all eight candidates, selects the first accepted one without branching, and runs the child stream as a traced loop.

Shape gradients use the implicit derivative of the Gamma CDF, `dx/dα = -∂F(x; α)/∂α ÷ f(x; α)` (Figurnov, Mohamed, and Mnih 2018), with Enzyme, Mooncake, and ForwardDiff alike.
Differentiating through the rejection test would bias the gradient, so the sampler is a primitive with that rule.
The derivative uses differentiated incomplete-gamma series and continued fractions.
Large shapes near the mean use a constant-work central expansion, avoiding cancellation and stalled floating-point increments.
The arithmetic runs in the shape's type, including inside device kernels.
The central branch begins at shape `10⁴` for `Float32` and `10⁶` for `Float64`.
Finite draws do not guarantee finite derivatives at extreme shapes: derivative arithmetic and upstream distribution constructors can overflow.
Rounded endpoints have zero pathwise tangents where the sampler controls differentiation.
In particular, Mooncake can produce NaN gradients for subnormal concentrations even when the sampled values are finite.

## Other distributions

Use the mutable bridge for Distributions' wider API:

```julia
rng = StatefulRNG(Philox4x32(123456))
values = rand(rng, Poisson(3.0), 1024)
```

This uses Distributions' algorithms, not the package's fixed-work mappings.
Even supported distribution names can produce different streams through the bridge.
