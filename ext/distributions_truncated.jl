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
    width::T
    tail_scale::T
end

@inline function _standard_distance(x, y, σ)
    difference = x - y
    if isinf(difference) && isfinite(x) && isfinite(y)
        return x / σ - y / σ
    end
    return difference / σ
end

@inline function _interpolate_interval(lo, hi, u)
    span = hi - lo
    return isfinite(span) ? fma(u, span, lo) : (one(u) - u) * lo + u * hi
end

# These laws have a simple exponential coordinate. Compute mass relative to
# the near bound so even an interval with two rounded CDFs of one stays usable.
struct _IntervalCodec{T,D,P} <: IR._MappedFillCodec
    base::D
    lo::T
    hi::T
    mass::P
end

@inline IR._fill_width(::_IntervalCodec{T}, ::Type) where {T} = IR._normal_bits(T)

@inline function _distribution_codec(d::_TruncatedQuantile{T}, device) where {T}
    lo, hi = T(minimum(d)), T(maximum(d))
    return _IntervalCodec(d.untruncated, lo, hi, _interval_mass(d.untruncated, lo, hi))
end

@inline function IR._cooperative_value(c::_IntervalCodec{T}, ::Type, raw) where {T}
    x = _interval_draw(c.base, c.lo, c.hi, c.mass, IR._open_midpoint(T, raw))
    return clamp(x, c.lo, c.hi)
end

@inline _interval_mass(d::Distributions.Exponential, lo, hi) = -expm1(-(hi - lo) / d.θ)
@inline function _interval_draw(d::Distributions.Exponential, lo, hi, mass, u)
    mass < eps(typeof(u)) && return fma(u, hi - lo, lo)
    return fma(-oftype(u, d.θ), log1p(-u * mass), lo)
end

@inline function _interval_mass(d::Distributions.Laplace, lo, hi)
    center = clamp(oftype(lo, d.μ), lo, hi)
    left = -expm1(_standard_distance(lo, center, d.θ))
    right = -expm1(_standard_distance(center, hi, d.θ))
    return (center, left, right)
end
@inline function _interval_draw(d::Distributions.Laplace, lo, hi, mass, u)
    center, left, right = mass
    left + right < eps(typeof(u)) && return fma(u, hi - lo, lo)
    # Interpolate from -left to right before inverting either half.
    p = u * right - (one(u) - u) * left
    return fma(-copysign(oftype(u, d.θ), p), log1p(-abs(p)), center)
end

@inline function _interval_mass(d::Distributions.Pareto, lo, hi)
    ratio = (hi - lo) / lo
    width = isfinite(ratio) ? log1p(ratio) : log(hi) - log(lo)
    return (-expm1(-d.α * width), width)
end
@inline function _interval_draw(d::Distributions.Pareto, lo, hi, mass, u)
    p, width = mass
    delta = p < eps(typeof(u)) ? u * width : -log1p(-u * p) / d.α
    return delta < log(floatmax(typeof(u))) / 2 ? fma(lo, expm1(delta), lo) :
           exp(log(lo) + delta)
end

@inline function _interval_mass(d::Distributions.Rayleigh, lo, hi)
    width = ((hi - lo) / d.σ) * ((hi / d.σ + lo / d.σ) / 2)
    return -expm1(-width)
end
@inline function _interval_draw(d::Distributions.Rayleigh, lo, hi, mass, u)
    # In the small-mass limit squared radius is uniform on the interval.
    if mass < eps(typeof(u))
        r = lo / hi
        s = sqrt(u + (one(u) - u) * r^2)
        # Rationalize s - r to round once, even for adjacent endpoints.
        return fma(u * (one(u) + r) / (s + r), hi - lo, lo)
    end
    return hypot(lo, d.σ * sqrt(-2 * log1p(-u * mass)))
end

@inline function _distribution_codec(d::_TruncatedGaussian{T}, device) where {T}
    μ, σ = T(d.untruncated.μ), T(d.untruncated.σ)
    lo, hi = T(minimum(d)), T(maximum(d))
    μ, lo, hi, transform = _normal_coordinates(d.untruncated, μ, σ, lo, hi)
    a = _standard_distance(lo, μ, σ)
    b = _standard_distance(hi, μ, σ)
    width = _standard_distance(hi, lo, σ)
    distance = max(lo - μ, μ - hi, zero(T))
    scale = isfinite(distance) ? σ / distance : inv(max(a, -b))
    return _TruncatedNormalCodec(
        device,
        transform,
        μ,
        σ,
        lo,
        hi,
        a,
        b,
        width,
        min(one(T), scale),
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

@inline function _normal_coordinates(::Distributions.LogNormal, μ, σ, lo, hi)
    median = exp(μ)
    anchor = clamp(median, lo, hi)
    isfinite(anchor) && anchor > zero(μ) || (anchor = one(μ))
    center = if iszero(σ)
        median
    elseif μ isa Float32
        Float32(Float64(μ) - log(Float64(anchor)))
    else
        μ - log(anchor)
    end
    return center,
    _log_ratio(lo, anchor),
    _log_ratio(hi, anchor),
    _LogInterval(lo, hi, anchor)
end

@inline function (f::_LogInterval)(z)
    x = abs(z) <= one(z) ? fma(f.anchor, expm1(z), f.anchor) : exp(log(f.anchor) + z)
    return clamp(x, f.lo, f.hi)
end

@inline IR._codec_takes(::_TruncatedNormalCodec{T}, ::Type) where {T} =
    (2 * _TRUNCATED_CANDIDATES, Val(Int(IR._normal_bits(T))))
@inline IR._fill_width(::_TruncatedNormalCodec{T}, ::Type) where {T} = _truncated_span(T)

@inline function _truncated_candidate(c::_TruncatedNormalCodec{T}, u, v) where {T}
    if c.lo < c.μ < c.hi
        if c.width > T(2)
            z = IR._normal_transform(c.device, u)
            return c.a <= z <= c.b, fma(c.σ, z, c.μ)
        end
        z = fma(u, c.width, c.a)
        return v < exp(-z * z / 2), _interpolate_interval(c.lo, c.hi, u)
    end

    # Reflect the left tail. At distance t from the bound a >= 0 the density
    # relative to its maximum is exp(-a*t - t^2/2).
    left = c.hi <= c.μ
    near = left ? c.hi : c.lo
    a = left ? -c.b : c.a
    r = c.tail_scale
    if c.width <= r
        t = u * c.width
        loss = a > one(T) ? u * (c.width / r) : a * t
        x = _interpolate_interval(near, left ? c.lo : c.hi, u)
        return v < exp(-loss - t * t / 2), x
    end

    # An exponential with rate max(1,a) leaves a Gaussian acceptance factor
    # centered on max(1-a,0). Never subtract two nearly equal tail CDFs.
    t = -r * log(u)
    z = t - max(one(T) - a, zero(T))
    return t <= c.width && v < exp(-z * z / 2), fma(left ? -c.σ : c.σ, t, near)
end

# On wide streams, include the bits above the engine's 64-bit ordinal.
# Normalize a cursor that just consumed the last lane of the previous block.
@inline _retry_parent(rng, cursor) = rng
@inline function _retry_parent(rng, cursor::IR._DenseBitCursor)
    start = IR._ensure_dense_cursor(rng, cursor)
    high = IR._first_block_word(start.block) >> (64 - IR._block_shift(rng))
    top = start.block isa Tuple ? last(start.block) : UInt64(0)
    return iszero(high | top) ? rng : IR.subrng(rng, _TRUNCATED_TAG, top, high)
end

@inline function _truncated_value(c::_TruncatedNormalCodec{T}, rng, cursor) where {T}
    iszero(c.σ) && return c.μ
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
        accepted && return c.transform(clamp(x, c.lo, c.hi))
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
