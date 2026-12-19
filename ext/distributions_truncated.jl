const _GaussianBase =
    Union{Distributions.Normal{<:_FloatType},Distributions.LogNormal{<:_FloatType}}
const _QuantileBase = Union{
    Distributions.Exponential{<:_FloatType},
    Distributions.Laplace{<:_FloatType},
    Distributions.Pareto{<:_FloatType},
    Distributions.Rayleigh{<:_FloatType},
}
const _TruncatedGaussian{T} =
    Distributions.Truncated{<:_GaussianBase,Distributions.Continuous,T}
const _TruncatedQuantile{T} =
    Distributions.Truncated{<:_QuantileBase,Distributions.Continuous,T}
const _TruncatedDraw{T} = Union{_TruncatedGaussian{T},_TruncatedQuantile{T}}
const _TRUNCATED_CANDIDATES = 8
const _TRUNCATED_TAG = 0x7472756e636e6f72

@inline _result_type(::_TruncatedDraw{T}) where {T} = T
@inline _truncated_span(T) = UInt16(2 * _TRUNCATED_CANDIDATES * IR._normal_bits(T))
@inline _distribution_span(::_TruncatedGaussian{T}) where {T} = _truncated_span(T)
@inline _distribution_span(::_TruncatedQuantile{T}) where {T} = IR._normal_bits(T)

@inline function _validate_distribution(d::_TruncatedDraw)
    base = d.untruncated
    _validate_distribution(base)
    lo, hi = extrema(d)
    valid = lo < hi
    if base isa _GaussianBase && iszero(base.σ)
        point = base isa Distributions.Normal ? base.μ : exp(_result_type(d)(base.μ))
        valid = lo <= point <= hi
    end
    valid || throw(ArgumentError("the truncation interval has zero probability"))
    return nothing
end

# The envelopes use distances from the nearer endpoint. Subtracting standardized
# endpoints instead loses the width of short intervals far from the mean.
struct _TruncatedNormalCodec{T,B,F}
    device::B
    transform::F
    μ::T
    σ::T
    lo::T
    hi::T
    a::T
    b::T
    proposal_width::T
    tail_scale::T
    point_mass::Bool
end

@inline function _standard_distance(x, y, σ)
    difference = x - y
    if isinf(difference) && isfinite(x) && isfinite(y)
        return x / σ - y / σ
    end
    return difference / σ
end

@inline _metal_float(device, x) = device isa IR._MetalBackend && x isa Float32

@inline function _interpolate_interval(device, lo, hi, u)
    if _metal_float(device, u) && max(abs(lo), abs(hi)) < sqrt(floatmin(Float32))
        a, b = ldexp(lo, 149), ldexp(hi, 149)
        return IR._from_subnormal_units(fma(u, b - a, a))
    end
    span = hi - lo
    return isfinite(span) ? fma(u, span, lo) : (one(u) - u) * lo + u * hi
end

@inline function _add_scaled(device, origin, σ, u, r = one(u))
    # Cover small intervals even when their uniform factor is tiny. Include
    # large Pareto factors in the bound so the scaled product cannot overflow.
    if _metal_float(device, u) &&
       abs(origin) < sqrt(floatmin(Float32)) &&
       abs(σ * r) * max(one(u), abs(u)) < sqrt(floatmin(Float32))
        # Split the shift so neither factor is flushed before the multiply.
        step = ldexp(σ, 75) * ldexp(r, 74)
        return IR._from_subnormal_units(fma(step, u, ldexp(origin, 149)))
    end
    return fma(σ, r * u, origin)
end

# These laws have a simple exponential coordinate. Compute mass relative to
# the near bound so even an interval with two rounded CDFs of one stays usable.
struct _IntervalCodec{T,D,P,B} <: IR._MappedFillCodec
    base::D
    lo::T
    hi::T
    mass::P
    device::B
end

@inline IR._fill_width(::_IntervalCodec{T}, ::Type) where {T} = IR._normal_bits(T)

@inline function _distribution_codec(d::_TruncatedQuantile{T}, device) where {T}
    lo, hi = T(minimum(d)), T(maximum(d))
    return _IntervalCodec(
        d.untruncated,
        lo,
        hi,
        _interval_mass(d.untruncated, lo, hi),
        device,
    )
end

@inline function IR._cooperative_value(c::_IntervalCodec{T}, ::Type, raw) where {T}
    x = _interval_draw(c.base, c.lo, c.hi, c.mass, IR._open_midpoint(T, raw), c.device)
    return clamp(x, c.lo, c.hi)
end

@inline _interval_mass(d::Distributions.Exponential, lo, hi) = -expm1(-(hi - lo) / d.θ)
@inline function _interval_draw(d::Distributions.Exponential, lo, hi, mass, u, device)
    mass < eps(typeof(u)) && return _interpolate_interval(device, lo, hi, u)
    return _add_scaled(device, lo, -oftype(u, d.θ), log1p(-u * mass))
end

@inline function _interval_mass(d::Distributions.Laplace, lo, hi)
    center = clamp(oftype(lo, d.μ), lo, hi)
    left = -expm1(_standard_distance(lo, center, d.θ))
    right = -expm1(_standard_distance(center, hi, d.θ))
    return (center, left, right)
end
@inline function _interval_draw(d::Distributions.Laplace, lo, hi, mass, u, device)
    center, left, right = mass
    left + right < eps(typeof(u)) && return _interpolate_interval(device, lo, hi, u)
    # Interpolate from -left to right before inverting either half.
    p = u * right - (one(u) - u) * left
    return _add_scaled(device, center, -copysign(oftype(u, d.θ), p), log1p(-abs(p)))
end

@inline function _interval_mass(d::Distributions.Pareto, lo, hi)
    ratio = (hi - lo) / lo
    width = isfinite(ratio) ? log1p(ratio) : log(hi) - log(lo)
    return (-expm1(-d.α * width), width)
end
@inline function _interval_draw(d::Distributions.Pareto, lo, hi, mass, u, device)
    p, width = mass
    delta = p < eps(typeof(u)) ? u * width : -log1p(-u * p) / d.α
    return _exp_from_anchor(device, lo, delta, log(floatmax(typeof(u))) / 2)
end

@inline function _interval_mass(d::Distributions.Rayleigh, lo, hi)
    width = ((hi - lo) / d.σ) * ((hi / d.σ + lo / d.σ) / 2)
    return -expm1(-width), lo / hi
end
@inline function _interval_draw(d::Distributions.Rayleigh, lo, hi, mass, u, device)
    p, r = mass
    # In the small-mass limit squared radius is uniform on the interval.
    if p < eps(typeof(u))
        s = sqrt(u + (one(u) - u) * r^2)
        # Rationalize s - r to round once, even for adjacent endpoints.
        return _interpolate_interval(device, lo, hi, u * (one(u) + r) / (s + r))
    end
    z = sqrt(-2 * log1p(-u * p))
    # Keep the step unrounded until the final radius, even if σ is the
    # smallest subnormal. Measure both legs in units of that subnormal.
    T = typeof(u)
    if max(lo, d.σ) < sqrt(floatmin(T))
        shift = precision(T) - 1 - exponent(floatmin(T))
        x = _radius(ldexp(lo, shift), ldexp(T(d.σ), shift) * z)
        return _metal_float(device, u) ? IR._from_subnormal_units(x) : ldexp(x, -shift)
    end
    return _radius(lo, d.σ * z)
end

@inline function _radius(lo, step)
    if step < lo
        # Form the increment before adding lo. A rounded hypot factor can
        # otherwise map every draw in an adjacent interval to lo.
        r = step / lo
        return fma(step, r / (sqrt(one(r) + r^2) + one(r)), lo)
    end
    return hypot(lo, step)
end

@inline function _distribution_codec(d::_TruncatedGaussian{T}, device) where {T}
    μ, σ = T(d.untruncated.μ), T(d.untruncated.σ)
    lo, hi = T(minimum(d)), T(maximum(d))
    μ, lo, hi, transform = _normal_coordinates(d.untruncated, μ, σ, lo, hi)
    a = _standard_distance(lo, μ, σ)
    b = _standard_distance(hi, μ, σ)
    width = _standard_distance(hi, lo, σ)
    distance = max(lo - μ, μ - hi, zero(T))
    scale = min(one(T), isfinite(distance) ? σ / distance : inv(max(a, -b)))
    # Measure the interval in proposal units before device arithmetic can
    # flush both the standardized width and the tail scale to zero.
    proposal_width = iszero(scale) ? T(Inf) : width / scale
    return _TruncatedNormalCodec(
        device,
        transform,
        μ,
        σ,
        lo,
        hi,
        a,
        b,
        proposal_width,
        scale,
        iszero(σ),
    )
end

struct _LogInterval{T}
    lo::T
    hi::T
    anchor::T
end

@inline _normal_coordinates(::Distributions.Normal, μ, σ, lo, hi) = (μ, lo, hi, identity)

# Center the logs at the median or the nearer endpoint. Absolute logs can
# round an entire interval to one value, including in a one-sided tail.
@inline _log_ratio(x, anchor) =
    abs(x - anchor) <= anchor / 2 ? log1p((x - anchor) / anchor) : log(x) - log(anchor)

@inline _log_center(μ::Float32, anchor) = Float32(Float64(μ) - log(Float64(anchor)))

# Keep the low part of log(anchor) when the rounded logarithm equals μ.
# Use the same subnormal normalization as Base's Float64 power function.
@inline function _log_center(μ::Float64, anchor)
    bits = reinterpret(UInt64, anchor)
    if issubnormal(anchor)
        bits = reinterpret(UInt64, anchor * 0x1p52) - (UInt64(52) << 52)
    end
    hi, lo = Base.Math._log_ext(bits)
    return (μ - hi) - lo
end

@inline function _normal_coordinates(::Distributions.LogNormal, μ, σ, lo, hi)
    median = exp(μ)
    anchor = clamp(median, lo, hi)
    isfinite(anchor) && anchor > zero(μ) || (anchor = one(μ))
    center = iszero(σ) ? median : _log_center(μ, anchor)
    return center,
    _log_ratio(lo, anchor),
    _log_ratio(hi, anchor),
    _LogInterval(lo, hi, anchor)
end

@inline function _exp_from_anchor(device, anchor, z, cutoff)
    abs(z) <= cutoff && return _add_scaled(device, anchor, anchor, expm1(z))
    # Metal flushes subnormal inputs to log and subnormal outputs from exp.
    if _metal_float(device, z)
        a =
            anchor < floatmin(Float32) ? log(ldexp(anchor, 32)) - 32 * log(2.0f0) :
            log(anchor)
        y = a + z
        y < log(floatmin(Float32)) &&
            return IR._from_subnormal_units(exp(y + 149 * log(2.0f0)))
        return exp(y)
    end
    return exp(log(anchor) + z)
end

@inline _normal_value(::typeof(identity), device, z) = z
@inline _normal_value(f::_LogInterval, device, z) =
    clamp(_exp_from_anchor(device, f.anchor, z, one(z)), f.lo, f.hi)

@inline IR._codec_takes(::_TruncatedNormalCodec{T}, ::Type) where {T} =
    (2 * _TRUNCATED_CANDIDATES, Val(Int(IR._normal_bits(T))))
@inline IR._fill_width(::_TruncatedNormalCodec{T}, ::Type) where {T} = _truncated_span(T)

@inline function _truncated_candidate(c::_TruncatedNormalCodec{T}, u, v) where {T}
    if c.a < zero(T) < c.b
        if c.proposal_width > T(2)
            z = IR._normal_transform(c.device, u)
            return c.a <= z <= c.b, _add_scaled(c.device, c.μ, c.σ, z)
        end
        z = fma(u, c.proposal_width, c.a)
        return v < exp(-z * z / 2), _interpolate_interval(c.device, c.lo, c.hi, u)
    end

    # Reflect the left tail. At distance t from the bound a >= 0 the density
    # relative to its maximum is exp(-a*t - t^2/2).
    left = c.b <= zero(T)
    near = left ? c.hi : c.lo
    a = left ? -c.b : c.a
    r = c.tail_scale
    if c.proposal_width <= one(T)
        s = u * c.proposal_width
        t = s * r
        loss = a > one(T) ? s : a * t
        x = _interpolate_interval(c.device, near, left ? c.lo : c.hi, u)
        return v < exp(-loss - t * t / 2), x
    end

    # An exponential with rate max(1,a) leaves a Gaussian acceptance factor
    # centered on max(1-a,0). Never subtract two nearly equal tail CDFs.
    e = -log(u)
    z = r * e - max(one(T) - a, zero(T))
    x = _add_scaled(c.device, near, left ? -c.σ : c.σ, e, r)
    return e <= c.proposal_width && v < exp(-z * z / 2), x
end

# On wide streams, include the bits above the engine's 64-bit ordinal.
# Normalize a cursor that just consumed the last lane of the previous block.
@inline _retry_parent(rng, cursor) = rng
@inline function _retry_parent(rng::IR._ScalarUniformGenerators, cursor::IR._DenseBitCursor)
    start = IR._ensure_dense_cursor(rng, cursor)
    high = IR._first_block_word(start.block) >> (64 - IR._block_shift(rng))
    top = start.block isa Tuple ? last(start.block) : UInt64(0)
    return iszero(high | top) ? rng : IR.subrng(rng, _TRUNCATED_TAG, top, high)
end

@inline function _truncated_value(c::_TruncatedNormalCodec{T}, rng, cursor) where {T}
    c.point_mass && return c.μ
    start = cursor
    width = Val(Int(IR._normal_bits(T)))
    attempt = 0
    while true
        if attempt == _TRUNCATED_CANDIDATES
            purpose = xor(IR._cursor_ordinal(rng, start), _TRUNCATED_TAG)
            rng, cursor = IR._child_cursor(_retry_parent(rng, start), purpose)
        end
        first, cursor = IR._take_bits(rng, cursor, width)
        second, cursor = IR._take_bits(rng, cursor, width)
        accepted, x = _truncated_candidate(
            c,
            IR._open_midpoint(T, first),
            IR._open_midpoint(T, second),
        )
        # Only correct roundoff after the conditional acceptance test.
        accepted && return _normal_value(c.transform, c.device, clamp(x, c.lo, c.hi))
        attempt += 1
    end
end

@inline function IR._codec_take(c::_TruncatedNormalCodec, rng, cursor, ::Type{T}) where {T}
    value = _truncated_value(c, rng, cursor)
    count, width = IR._codec_takes(c, T)
    return value, IR._skip_takes(rng, cursor, count, width)
end

@inline function IR._transformed_draw_unchecked(
    c::_TruncatedNormalCodec,
    rng,
    position,
    ::Type,
)
    return _truncated_value(
        c,
        rng,
        IR._dense_cursor(rng, IR._position_block(position), position.bit),
    )
end
