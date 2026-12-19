# Gamma draws by Marsaglia and Tsang (2000) with a fixed stream span. A draw
# reserves one boost uniform and K candidates, each a normal and an open uniform
# on the normal's lattice: (2K + 1) n bits for n normal bits, whatever the shape.
# The first accepted candidate is the value; if all K reject, the draw continues
# the same test on a child stream keyed by its position, preserving the rejection
# rule while the parent stream advances by the fixed span. Shapes below one
# draw Gamma(shape + 1) and multiply by u^(1/shape), with the power taken in log
# space. The boost comes first, so it shares its block with the first candidate.
#
# The Distributions extension maps its types onto these codecs. The sampler
# lives here, with no Distributions dependency, so that AD extensions can attach
# the implicit shape derivative to `_gamma_value` and `_gamma_log_value`.

const _GAMMA_CANDIDATES = 8

# The floating-point type a parameter's value decodes in. AD extensions add
# methods for their number types.
@inline _primal_float(::Type{T}) where {T<:AbstractFloat} = T
@inline _primal_value(value::AbstractFloat) = value
@inline _scale_tangent(direction, derivative) =
    iszero(direction) ? zero(direction) : direction * derivative

@inline _gamma_span(::Type{F}, candidates::Int) where {F} =
    UInt16((2candidates + 1) * _normal_bits(F))

# The Marsaglia-Tsang constants depend only on the shape, so the codec holds
# them. `candidates` is `_GAMMA_CANDIDATES` in every public draw.
struct _GammaCodec{T,B<:_BackendToken}
    shape::T
    scale::T
    d::T
    c::T
    device::B
    candidates::Int
end

function _GammaCodec(shape::T, scale::T, device, candidates::Int) where {T}
    d = (shape < one(T) ? shape + one(T) : shape) - one(T) / T(3)
    return _GammaCodec(shape, scale, d, inv(sqrt(T(9) * d)), device, candidates)
end

@inline _codec_float(::_GammaCodec{T}) where {T} = _primal_float(T)

@inline function _gamma_candidate(x::F, u::F, d::F, c::F) where {F}
    v = one(F) + c * x
    v <= zero(F) && return false, zero(F)
    v = v * v * v
    squared = x * x
    # The squeeze accepts inside the exact region and skips the logarithm.
    accepted =
        u < one(F) - F(0.0331) * squared * squared ||
        log(u) < squared / 2 + d * (one(F) - v + log(v))
    return accepted, d * v
end

const _GAMMA_TAG = 0x67616d6d61636869

@inline _position_index(rng, p::_Position64) = (p.block << _block_shift(rng)) + p.bit
@inline _position_index(rng, p::_Position128) = (p.lo << _block_shift(rng)) + p.bit

# `ordinal` is the stream index of the draw's first bit, so the child stream
# depends on where the draw sits and not on how the engine counts positions.
@noinline function _gamma_child(codec::_GammaCodec{F}, rng, ordinal::UInt64) where {F}
    child, cursor = _child_cursor(rng, xor(ordinal, _GAMMA_TAG))
    n = Int(_normal_bits(F))
    while true
        normal_raw, cursor = _take_bits(child, cursor, Val(n))
        raw, cursor = _take_bits(child, cursor, Val(64))
        x = _normal_from_bits(codec.device, F, normal_raw)
        accepted, g =
            _gamma_candidate(x, _open_midpoint(F, raw >> (64 - n)), codec.d, codec.c)
        accepted && return g
    end
end

# The first accepted candidate's Gamma(shape) value, or Gamma(shape + 1) for a
# shape below one, and the boost uniform's raw bits.
@inline function _gamma_base(codec::_GammaCodec{F}, rng, ordinal, cursor) where {F}
    n = Val(Int(_normal_bits(F)))
    boost_raw, cursor = _take_bits(rng, cursor, n)
    accepted, g = false, zero(F)
    for _ = 1:codec.candidates
        normal_raw, cursor = _take_bits(rng, cursor, n)
        uniform_raw, cursor = _take_bits(rng, cursor, n)
        x = _normal_from_bits(codec.device, F, normal_raw)
        accepted, g = _gamma_candidate(x, _open_midpoint(F, uniform_raw), codec.d, codec.c)
        accepted && break
    end
    accepted || (g = _gamma_child(codec, rng, ordinal))
    return g, boost_raw
end

# The standard Gamma(shape) draw whose first bit has stream index `ordinal`,
# read from `cursor`, and its logarithm, which stays finite where a small
# shape's value underflows. `shape` repeats the codec's shape so that an AD rule
# can give the draw its implicit shape derivative instead of differentiating the
# rejection test.
@inline function _gamma_value(
    shape::F,
    codec::_GammaCodec{F},
    rng,
    ordinal,
    cursor,
) where {F<:AbstractFloat}
    g, boost_raw = _gamma_base(codec, rng, ordinal, cursor)
    shape < one(F) || return g
    return g * exp(log(_open_midpoint(F, boost_raw)) / shape)
end

@inline function _gamma_log_value(
    shape::F,
    codec::_GammaCodec{F},
    rng,
    ordinal,
    cursor,
) where {F<:AbstractFloat}
    g, boost_raw = _gamma_base(codec, rng, ordinal, cursor)
    shape < one(F) || return log(g)
    return log(g) + log(_open_midpoint(F, boost_raw)) / shape
end

# The digamma function for a positive argument: the recurrence moves it to at
# least 7, where the asymptotic series with Bernoulli coefficients holds.
@inline function _digamma(x::F) where {F<:AbstractFloat}
    ψ = zero(F)
    while x < F(7)
        ψ -= inv(x)
        x += one(F)
    end
    t = inv(x)
    ψ += log(x) - t / 2
    t *= t
    coefficients = (1 / 12, -1 / 120, 1 / 252, -1 / 240, 1 / 132, -691 / 32760, 1 / 12)
    return ψ - t * evalpoly(t, map(F, coefficients))
end

# Near g = shape both expansions need about sqrt(74 shape) terms in Float64.
@inline _gamma_expansion_terms(shape::F) where {F} =
    200 + unsafe_trunc(Int, 12 * sqrt(min(shape, F(1e12))))

@inline _large_gamma_shape(shape::Float32) = shape >= 1.0f4
@inline _large_gamma_shape(shape::Float64) = shape >= 1e6
@inline _large_gamma_shape(shape::AbstractFloat) = false
@inline _gamma_central_radius(::Type{Float32}) = 0.062f0
@inline _gamma_central_radius(::Type{Float64}) = 0.01

# The density transport equation v' + ((a-1)/x-1)v = digamma(a)-log(x),
# with delta=(x-a)/a, gives v=P0(delta)+P1(delta)/a+P2(delta)/a^2.
# These central series avoid cancellation and increments smaller than an ulp.
# The finite normal lattice keeps large-shape draws inside |delta| < 0.062.
@inline function _large_gamma_derivative(a::F, delta::F) where {F}
    p0 = evalpoly(delta, map(F, (1, 1 / 2, -1 / 6, 1 / 12, -1 / 20, 1 / 30, -1 / 42)))
    p1 = evalpoly(delta, map(F, (1 / 6, 1 / 12, -1 / 30, 1 / 60, -1 / 105)))
    p2 = evalpoly(delta, map(F, (1 / 60, 1 / 60, -1 / 210)))
    r = inv(a)
    return p0 + r * (p1 + r * p2)
end

# d log(g) / d shape of a standard Gamma(shape) draw g is -dP/dshape / (g p(g))
# for the regularized incomplete gamma function P and the Gamma density p, by
# the implicit function theorem (Figurnov, Mohamed, and Mnih 2018). P comes from
# its series where g <= 1 or g < shape, and 1 - P from its continued fraction
# elsewhere, as in Cephes; each is differentiated term by term, as in Eigen's
# igamma derivative. The prefactor g^shape e^-g / Gamma(shape) cancels against
# g p(g), so the result needs only log(g) and digamma, and stays finite where a
# small shape's draw underflows. The arithmetic runs in the shape's type, so it
# also runs in a device kernel.
@inline function _gamma_log_shape_derivative(shape::F, log_g::F) where {F<:AbstractFloat}
    if _large_gamma_shape(shape)
        delta = expm1(log_g - log(shape))
        abs(delta) <= _gamma_central_radius(F) &&
            return _large_gamma_derivative(shape, delta) * exp(-log_g)
    end
    g = exp(log_g)
    g <= one(F) || g < shape || return _gamma_fraction_log_derivative(shape, g, log_g)
    return _gamma_series_log_derivative(shape, g, log_g)
end

@inline function _gamma_shape_derivative(shape::F, g::F) where {F<:AbstractFloat}
    iszero(g) && return zero(F)
    if _large_gamma_shape(shape)
        delta = (g - shape) / shape
        abs(delta) <= _gamma_central_radius(F) &&
            return _large_gamma_derivative(shape, delta)
    end
    return g * _gamma_log_shape_derivative(shape, log(g))
end

# P = g^a e^-g / Gamma(a + 1) S with S = sum_k g^k / prod_{j <= k} (a + j).
@inline function _gamma_series_log_derivative(a::F, x::F, log_x::F) where {F}
    term, sum, term_slope, sum_slope = one(F), one(F), zero(F), zero(F)
    denominator = a
    for _ = 1:_gamma_expansion_terms(a)
        denominator += one(F)
        ratio = x / denominator
        term_slope = (term_slope - term / denominator) * ratio
        term *= ratio
        sum += term
        sum_slope += term_slope
        term <= eps(F) * sum && abs(term_slope) <= eps(F) * abs(sum_slope) && break
    end
    return -(sum_slope + sum * (log_x - _digamma(a + one(F)))) / a
end

# 1 - P = g^a e^-g / Gamma(a) f for the Cephes continued fraction f, whose
# convergents p / q follow a three-term recurrence; the slopes follow its
# derivative in a. Both rescale together when the convergents grow large.
@inline function _gamma_fraction_log_derivative(a::F, x::F, log_x::F) where {F}
    y = one(F) - a
    z = x + y + one(F)
    c = zero(F)
    p0, q0, p1, q1 = one(F), x, x + one(F), z * x
    dp0, dq0, dp1, dq1 = zero(F), zero(F), zero(F), -x
    fraction = p1 / q1
    slope = (dp1 - fraction * dq1) / q1
    large = inv(eps(F))
    for _ = 1:_gamma_expansion_terms(a)
        c += one(F)
        y += one(F)
        z += F(2)
        yc = y * c
        p = p1 * z - p0 * yc
        q = q1 * z - q0 * yc
        dp = dp1 * z - p1 - dp0 * yc + p0 * c
        dq = dq1 * z - q1 - dq0 * yc + q0 * c
        if !iszero(q)
            next_fraction = p / q
            next_slope = (dp - next_fraction * dq) / q
            converged =
                abs(next_fraction - fraction) <= eps(F) * abs(next_fraction) &&
                abs(next_slope - slope) <= eps(F) * abs(next_slope)
            fraction, slope = next_fraction, next_slope
            converged && break
        end
        p0, p1, q0, q1 = p1, p, q1, q
        dp0, dp1, dq0, dq1 = dp1, dp, dq1, dq
        if abs(p) > large
            p0, p1, q0, q1 = p0 / large, p1 / large, q0 / large, q1 / large
            dp0, dp1, dq0, dq1 = dp0 / large, dp1 / large, dq0 / large, dq1 / large
        end
    end
    return slope + fraction * (log_x - _digamma(a))
end

# A standard Gamma(shape) draw, or its logarithm, at a traced generator's held
# position, with `candidates` as in `_GammaCodec`. The Reactant extension owns
# the method.
function _traced_gamma end

@inline _gamma_cursor(rng, position) =
    _dense_cursor(rng, _position_block(position), position.bit)

# InverseGamma(shape, scale) is scale over a standard Gamma(shape) draw.
struct _InverseGammaCodec{G<:_GammaCodec}
    gamma::G
end

# Beta(a, b) is X / (X + Y) for X ~ Gamma(a) and Y ~ Gamma(b) in consecutive
# spans, taken from their logarithms so that small shapes never give 0 / 0.
struct _BetaCodec{G<:_GammaCodec}
    a::G
    b::G
end

# TDist(nu) is a normal over sqrt(chi2 / nu), with chi2 = 2 Gamma(nu / 2) in
# the span after the normal.
struct _TDistCodec{G<:_GammaCodec,T}
    gamma::G
    ν::T
end

const _GammaFamilyCodec = Union{_GammaCodec,_InverseGammaCodec,_BetaCodec,_TDistCodec}

@inline _fill_width(codec::_GammaCodec, ::Type) =
    _gamma_span(_codec_float(codec), codec.candidates)
@inline _fill_width(codec::_InverseGammaCodec, ::Type{T}) where {T} =
    _fill_width(codec.gamma, T)
@inline _fill_width(codec::_BetaCodec, ::Type{T}) where {T} =
    UInt16(2 * _fill_width(codec.a, T))
@inline _fill_width(codec::_TDistCodec, ::Type{T}) where {T} =
    UInt16(_normal_bits(_codec_float(codec.gamma)) + _fill_width(codec.gamma, T))

# Every family draw reads equal-width takes: the boost and the candidate pairs
# of each Gamma draw, and the leading normal of a TDist draw.
@inline _codec_takes(codec::_GammaCodec, ::Type) =
    (2codec.candidates + 1, Val(Int(_normal_bits(_codec_float(codec)))))
@inline _codec_takes(codec::_InverseGammaCodec, ::Type{T}) where {T} =
    _codec_takes(codec.gamma, T)
@inline function _codec_takes(codec::_BetaCodec, ::Type{T}) where {T}
    count, width = _codec_takes(codec.a, T)
    return 2count, width
end
@inline function _codec_takes(codec::_TDistCodec, ::Type{T}) where {T}
    count, width = _codec_takes(codec.gamma, T)
    return count + 1, width
end

# Scale belongs to the family map, not the standard draw or its AD primitive.
@inline _standard_gamma(codec::_GammaCodec) = _GammaCodec(
    codec.shape,
    one(codec.scale),
    codec.d,
    codec.c,
    codec.device,
    codec.candidates,
)
@inline _gamma_draw(codec::_GammaCodec, rng, cursor) = _gamma_value(
    codec.shape,
    _standard_gamma(codec),
    rng,
    _cursor_ordinal(rng, cursor),
    cursor,
)
@inline _gamma_log_draw(codec::_GammaCodec, rng, cursor) = _gamma_log_value(
    codec.shape,
    _standard_gamma(codec),
    rng,
    _cursor_ordinal(rng, cursor),
    cursor,
)

# Subnormal shapes can overflow both log-Gamma draws before their ratio is
# formed. Compare the boost terms at a common scale, then add the finite base
# logs only when that difference is representable. The same held bits are read.
@inline function _gamma_boost_log(codec::_GammaCodec, rng, cursor)
    F = _codec_float(codec)
    raw, _ = _take_bits(rng, cursor, Val(Int(_normal_bits(F))))
    return log(_open_midpoint(F, raw))
end

@inline function _tiny_gamma_log_difference(a, b, rng, cursor_a, cursor_b)
    boost_a = _gamma_boost_log(a, rng, cursor_a)
    boost_b = _gamma_boost_log(b, rng, cursor_b)
    delta = _scaled_boost_difference(a.shape, b.shape, boost_a, boost_b)
    isinf(delta) && return delta
    base_a = _GammaCodec(a.shape + one(a.shape), a.scale, a.device, a.candidates)
    base_b = _GammaCodec(b.shape + one(b.shape), b.scale, b.device, b.candidates)
    return delta +
           (_gamma_log_draw(base_a, rng, cursor_a) - _gamma_log_draw(base_b, rng, cursor_b))
end

@inline function _scaled_boost_difference(a, b, boost_a, boost_b)
    F = _primal_float(typeof(a))
    shift = 8sizeof(F)
    # ldexp preserves subnormals even on Metal, whose division flushes them.
    scaled_a, scaled_b = ldexp(a, shift), ldexp(b, shift)
    scale = min(scaled_a, scaled_b)
    delta = (boost_a * (scale / scaled_a) - boost_b * (scale / scaled_b)) / scale
    return delta * ldexp(one(F), shift)
end

@noinline function _tiny_beta_value(codec::_BetaCodec, rng, cursor_a, cursor_b)
    delta = _tiny_gamma_log_difference(codec.b, codec.a, rng, cursor_b, cursor_a)
    # The rounded endpoint has zero pathwise tangent. Avoid 0 * Inf in AD.
    isinf(delta) && return delta > zero(delta) ? zero(codec.a.shape) : one(codec.a.shape)
    return _beta_with_endpoint_tangent(codec.a.device, delta)
end

@inline function _tiny_beta_shapes(codec::_BetaCodec)
    F = _codec_float(codec.a)
    return max(_primal_value(codec.a.shape), _primal_value(codec.b.shape)) <
           _gamma_log_overflow_bound(F)
end

# Leave a factor of two for rounding at the largest boost's overflow bound.
@inline _gamma_log_overflow_bound(::Type{F}) where {F} =
    F(2 * (Int(_normal_bits(F)) + 1)) * log(F(2)) / floatmax(F)

@noinline function _tiny_beta_at(codec::_BetaCodec, rng, position, ::Type{T}) where {T}
    cursor = _gamma_cursor(rng, position)
    return _tiny_beta_value(codec, rng, cursor, _second_gamma_cursor(codec, rng, cursor))
end

# The second Gamma draw of a Beta draw starts where the first one's span ends.
@inline function _second_gamma_cursor(codec::_BetaCodec, rng, cursor)
    count, width = _codec_takes(codec.a, Nothing)
    return _skip_takes(rng, cursor, count, width)
end

# The normal of a TDist draw, and the cursor of the Gamma draw after it.
@inline function _tdist_normal(codec::_TDistCodec, rng, cursor)
    F = _codec_float(codec.gamma)
    normal_raw, cursor = _take_bits(rng, cursor, Val(Int(_normal_bits(F))))
    return _normal_from_bits(codec.gamma.device, F, normal_raw), cursor
end

# For n normal bits, the boost log is at least -(n+1)log(2). An accepted
# boosted base has log(g) > log(2/3)-3(n+1)log(2)/2-11/2. These cutoffs
# conservatively bound shapes whose standard draw can become subnormal.
@inline _gamma_log_cutoff(::Type{Float32}) = 0.3f0
@inline _gamma_log_cutoff(::Type{Float64}) = 0.06
@inline _gamma_log_scaling(shape) =
    _primal_value(shape) < _gamma_log_cutoff(_primal_float(typeof(shape)))

@inline function _gamma_scale_shift(scale::F) where {F}
    limit = exponent(floatmax(F))
    return clamp(-exponent(scale), -limit, limit)
end

# A package-owned boundary lets AD backends preserve ldexp's subnormal handling.
@inline _gamma_ldexp(value, power::Int) = ldexp(value, power)

@inline function _scaled_gamma_log(scale, log_g)
    F = _primal_float(typeof(scale))
    shift = _gamma_scale_shift(_primal_value(scale))
    # A normalized scale keeps log's derivative finite at subnormal scales.
    # This path serves only underflowed standard draws; normal draws retain
    # their original multiplication/division and AD ordering.
    log_scale = log(_gamma_ldexp(scale, shift)) - F(shift) * log(F(2))
    value = exp(log_scale + log_g)
    return iszero(_primal_value(value)) ? zero(value) : value
end

@inline function _scaled_gamma_shape_slope(scale, log_g, log_slope, value)
    value >= floatmin(typeof(value)) && return value * log_slope
    # A rounded-zero value can still have a representable subnormal slope.
    isfinite(log_slope) || return zero(value)
    return _scaled_gamma_log(scale, log_g + log(log_slope))
end

@inline function _gamma_log_family_value(codec::_GammaCodec, rng, cursor)
    g = _gamma_draw(codec, rng, cursor)
    if _primal_value(g) >= floatmin(_codec_float(codec)) || _primal_value(codec.scale) <= 1
        return codec.scale * g
    end
    return _scaled_gamma_log(codec.scale, _gamma_log_draw(codec, rng, cursor))
end
@inline function _gamma_log_family_value(codec::_InverseGammaCodec, rng, cursor)
    gamma = codec.gamma
    g = _gamma_draw(gamma, rng, cursor)
    F = _codec_float(gamma)
    x, scale = _primal_value(g), _primal_value(gamma.scale)
    if x >= floatmin(F)
        # Differentiating scale/g through g can overflow or underflow the
        # intermediate scale/g² even when its shape derivative is finite.
        if sqrt(floatmin(F)) <= x <= sqrt(floatmax(F)) &&
           (x >= one(F) || scale / x <= floatmax(F) * x)
            return gamma.scale / g
        end
        # A rounded-zero quotient can still have a finite scale derivative.
        x > one(F) && scale <= floatmin(F) * x && return gamma.scale / g
    end
    return _scaled_gamma_log(gamma.scale, -_gamma_log_draw(gamma, rng, cursor))
end

@inline function _inverse_gamma_log_scaling(gamma)
    shape, scale = _primal_value(gamma.shape), _primal_value(gamma.scale)
    bound = sqrt(floatmax(_codec_float(gamma)))
    return shape < one(shape) || shape >= bound / 2 || scale >= bound
end

@inline function _family_value(codec::_GammaCodec, rng, cursor)
    _gamma_log_scaling(codec.shape) && return _gamma_log_family_value(codec, rng, cursor)
    return codec.scale * _gamma_draw(codec, rng, cursor)
end
@inline function _family_value(codec::_InverseGammaCodec, rng, cursor)
    _inverse_gamma_log_scaling(codec.gamma) &&
        return _gamma_log_family_value(codec, rng, cursor)
    return codec.gamma.scale / _gamma_draw(codec.gamma, rng, cursor)
end
# Compute the smaller fraction first, so neither exp overflow nor rounding
# 1 + a small weight to one can erase a representable tail.
@inline function _beta_from_log_difference(delta)
    lower = delta > zero(delta)
    ratio = exp(ifelse(lower, -delta, delta))
    tail = ratio / (one(ratio) + ratio)
    return ifelse(lower, tail, one(tail) - tail)
end

# exp(-delta) in units of the smallest subnormal, for backends that flush it.
@inline function _beta_subnormal_units(delta, ::Type{T}) where {T}
    shift = precision(T) - 1 - exponent(floatmin(T))
    # The high part of log(2) times either shift is exact in both precisions.
    high, low = T(0.693145751953125), T(1.4286068203094172e-6)
    return exp((T(shift) * high - delta) + T(shift) * low)
end

@inline _beta_fraction(device, delta) = _beta_from_log_difference(delta)
@inline function _beta_fraction(::_MetalBackend, delta)
    _primal_float(typeof(delta)) === Float32 || return _beta_from_log_difference(delta)
    _primal_value(delta) < -log(floatmin(Float32)) &&
        return _beta_from_log_difference(delta)
    return _from_subnormal_units(_beta_subnormal_units(delta, Float32))
end

# A subnormal Float32's fraction bits count units of 2^-149. A dual partial
# in those units may be large enough for ordinary normalized arithmetic.
@inline function _from_subnormal_units(units::Float32)
    abs(units) >= Float32(1 << 23) && return ldexp(units, -149)
    return copysign(reinterpret(Float32, round(UInt32, abs(units))), units)
end

@inline function _beta_value(device, log_x, log_y)
    delta = log_y - log_x
    isinf(delta) && return delta > zero(delta) ? zero(log_x) : one(log_x)
    return _beta_with_endpoint_tangent(device, delta)
end

@inline function _beta_with_endpoint_tangent(device, delta)
    value = _beta_fraction(device, delta)
    primal = _primal_value(value)
    iszero(reinterpret(Unsigned, primal)) && return zero(value)
    isone(primal) && return one(value)
    return value
end
@inline function _family_value(codec::_BetaCodec, rng, cursor)
    _tiny_beta_shapes(codec) && return _tiny_beta_value(
        codec,
        rng,
        cursor,
        _second_gamma_cursor(codec, rng, cursor),
    )
    log_x = _gamma_log_draw(codec.a, rng, cursor)
    second = _second_gamma_cursor(codec, rng, cursor)
    log_y = _gamma_log_draw(codec.b, rng, second)
    return _beta_value(codec.a.device, log_x, log_y)
end
# Split the inverse square root into two factors. Multiplying the normal and
# scale first retains finite tails even when the inverse square root overflows.
@inline function _tdist_from_log(z, ν, log_g)
    factor = exp(-log_g / 4)
    return ((z * sqrt(ν) * sqrt(oftype(ν, 0.5))) * factor) * factor
end

@inline function _family_value(codec::_TDistCodec, rng, cursor)
    z, cursor = _tdist_normal(codec, rng, cursor)
    _gamma_log_scaling(codec.gamma.shape) &&
        return _tdist_from_log(z, codec.ν, _gamma_log_draw(codec.gamma, rng, cursor))
    g = _gamma_draw(codec.gamma, rng, cursor)
    return z * sqrt(codec.ν / (2 * g))
end

@inline _transformed_draw_unchecked(codec::_GammaFamilyCodec, rng, position, ::Type) =
    _family_value(codec, rng, _gamma_cursor(rng, position))

# A built-in draw at a position finds the second Gamma span from the position,
# which keeps a smaller state live through the first draw than its cursor. On
# an A100 the cursor form cost Float64 Beta fills 3.4 %.
@inline function _transformed_draw_unchecked(
    codec::_BetaCodec,
    rng::_ScalarUniformGenerators,
    position,
    ::Type,
)
    return _draw_transform(codec)(codec, rng, position, _codec_float(codec.a))
end

# A bulk launch chooses once on the host. Keeping the rare repair out of the
# ordinary kernel avoids raising its A100 register count from 68 to 102.
@inline _draw_transform(codec::_BetaCodec) =
    _tiny_beta_shapes(codec) ? _tiny_beta_at : _beta_at

# Select outside the device kernel so ordinary shapes do not carry log-path registers.
@inline _draw_transform(codec::_GammaCodec) =
    _gamma_log_scaling(codec.shape) ? _gamma_log_at : _gamma_at
@inline _draw_transform(codec::_InverseGammaCodec) =
    _inverse_gamma_log_scaling(codec.gamma) ? _gamma_log_at : _gamma_at
@inline _gamma_log_at(codec, rng, position, ::Type{T}) where {T} =
    _gamma_log_family_value(codec, rng, _gamma_cursor(rng, position))
@inline _gamma_at(codec::_GammaCodec, rng, position, ::Type{T}) where {T} =
    codec.scale * _gamma_draw(codec, rng, _gamma_cursor(rng, position))
@inline _gamma_at(codec::_InverseGammaCodec, rng, position, ::Type{T}) where {T} =
    codec.gamma.scale / _gamma_draw(codec.gamma, rng, _gamma_cursor(rng, position))

@inline function _beta_at(codec::_BetaCodec, rng, position, ::Type)
    log_x = _gamma_log_draw(codec.a, rng, _gamma_cursor(rng, position))
    count, width = _codec_takes(codec.a, Nothing)
    bits = UInt64(count) * UInt64(_val_count(width))
    second = _advance_position_unchecked(position, bits, UInt64(0), _block_shift(rng))
    log_y = _gamma_log_draw(codec.b, rng, _gamma_cursor(rng, second))
    return _beta_value(codec.a.device, log_x, log_y)
end

# The tangent of a family draw along a codec tangent, with every Gamma draw
# carrying its implicit shape derivative; `d` and `c` follow the shape, so their
# tangents carry nothing. AD rules on `_gamma_value` do not reach device kernels,
# so device fills differentiate the family through these instead.
@inline _gamma_tangent(codec, dcodec, g) =
    dcodec.shape * _gamma_shape_derivative(codec.shape, g)
@inline _gamma_log_tangent(codec, dcodec, log_g) =
    _scale_tangent(dcodec.shape, _gamma_log_shape_derivative(codec.shape, log_g))

@inline function _family_tangent(codec::_GammaCodec, dcodec, rng, cursor)
    g = _gamma_draw(codec, rng, cursor)
    if _gamma_log_scaling(codec.shape) && g < floatmin(typeof(g)) && codec.scale > 1
        log_g = _gamma_log_draw(codec, rng, cursor)
        value = _scaled_gamma_log(codec.scale, log_g)
        shape_slope = _scaled_gamma_shape_slope(
            codec.scale,
            log_g,
            _gamma_log_shape_derivative(codec.shape, log_g),
            value,
        )
        return _scale_tangent(dcodec.scale, exp(log_g)) +
               _scale_tangent(dcodec.shape, shape_slope)
    end
    return dcodec.scale * g + codec.scale * _gamma_tangent(codec, dcodec, g)
end
@inline function _family_tangent(codec::_InverseGammaCodec, dcodec, rng, cursor)
    gamma, dgamma = codec.gamma, dcodec.gamma
    g = _gamma_draw(gamma, rng, cursor)
    normal = g >= floatmin(typeof(g))
    log_g = normal ? log(g) : _gamma_log_draw(gamma, rng, cursor)
    value = normal ? gamma.scale / g : _scaled_gamma_log(gamma.scale, -log_g)
    shape_slope = _scaled_gamma_shape_slope(
        gamma.scale,
        -log_g,
        _gamma_log_shape_derivative(gamma.shape, log_g),
        value,
    )
    return _scale_tangent(dgamma.scale, normal ? inv(g) : exp(-log_g)) -
           _scale_tangent(dgamma.shape, shape_slope)
end
@inline function _family_tangent(codec::_BetaCodec, dcodec, rng, cursor)
    log_x = _gamma_log_draw(codec.a, rng, cursor)
    second = _second_gamma_cursor(codec, rng, cursor)
    log_y = _gamma_log_draw(codec.b, rng, second)
    value =
        _tiny_beta_shapes(codec) ? _tiny_beta_value(codec, rng, cursor, second) :
        _beta_value(codec.a.device, log_x, log_y)
    (iszero(reinterpret(Unsigned, value)) || isone(value)) && return zero(value)
    slope =
        _gamma_log_tangent(codec.b, dcodec.b, log_y) -
        _gamma_log_tangent(codec.a, dcodec.a, log_x)
    delta = log_y - log_x
    if codec.a.device isa _MetalBackend &&
       typeof(delta) === Float32 &&
       delta >= -log(floatmin(Float32))
        return _from_subnormal_units(-_beta_subnormal_units(delta, Float32) * slope)
    end
    # On the upper side, subtracting the rounded draw from one can lose most
    # of the smaller fraction, although it still determines the derivative.
    tail = delta < zero(delta) ? _beta_from_log_difference(-delta) : value
    return -tail * (one(tail) - tail) * slope
end
@inline function _family_tangent(codec::_TDistCodec, dcodec, rng, cursor)
    z, cursor = _tdist_normal(codec, rng, cursor)
    if _gamma_log_scaling(codec.gamma.shape)
        log_g = _gamma_log_draw(codec.gamma, rng, cursor)
        value = _tdist_from_log(z, codec.ν, log_g)
        dlog_g = _gamma_log_tangent(codec.gamma, dcodec.gamma, log_g)
        return _scale_tangent((dcodec.ν / codec.ν - dlog_g) / 2, value)
    end
    g = _gamma_draw(codec.gamma, rng, cursor)
    ratio = codec.ν / (2 * g)
    slope = dcodec.ν / (2 * g) - ratio / g * _gamma_tangent(codec.gamma, dcodec.gamma, g)
    return z * slope / (2 * sqrt(ratio))
end

@inline _transformed_tangent_unchecked(codec::_GammaFamilyCodec, dcodec, rng, position) =
    _family_tangent(codec, dcodec, rng, _gamma_cursor(rng, position))

# The cursor already sits at the draw, so the draw reads from it and the next
# draw starts a cursor past the span, skipping the candidates left unread.
@inline function _codec_take(codec::_GammaFamilyCodec, rng, cursor, ::Type{T}) where {T}
    value = _family_value(codec, rng, cursor)
    count, width = _codec_takes(codec, T)
    return value, _skip_takes(rng, cursor, count, width)
end
