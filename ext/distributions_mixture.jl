const _Mixture{T} = Distributions.MixtureModel{
    Distributions.Univariate,
    Distributions.Continuous,
    <:_FloatDistribution{T},
}

@inline _result_type(::_Mixture{T}) where {T} = T

@inline function _mixture_width(d::_Mixture)
    components = Distributions.components(d)
    isconcretetype(eltype(components)) ||
        throw(ArgumentError("mixture components must share a concrete distribution type"))
    weights = Distributions.probs(d)
    length(components) == length(weights) ||
        IR._weight_length_error(length(weights), length(components))
    isempty(components) && IR._invalid_weights()
    foreach(_validate_distribution, components)
    return IR._WEIGHT_BITS + _distribution_span(first(components))
end

@inline function _mixture_value(rng, d, prior)
    _, total, prepared, cumulative = prior
    cpu = IR.MLDataDevices.CPUDevice()(rng)
    label = _draw_categorical_unchecked(cpu, total, prepared, cumulative)
    component = Distributions.component(d, label)
    position = IR._advance_position_unchecked(rng, UInt64(IR._WEIGHT_BITS), UInt64(0))
    codec = _distribution_codec(component, rng.device)
    return IR._transformed_draw_unchecked(codec, rng, position, _result_type(component))
end

@inline function IR.rand_next(rng::IR._ScalarUniformGenerators, d::_Mixture{<:_FloatType})
    prior = _prepare_categorical_scalar(rng, d.prior)
    next_rng = IR._reserve_scalar(rng, _mixture_width(d))
    return _mixture_value(rng, d, prior), next_rng
end

@inline function IR.rand_at(
    rng::IR._ScalarUniformGenerators,
    d::_Mixture{<:_FloatType},
    index::Integer,
)
    prior = _prepare_categorical_scalar(rng, d.prior)
    return _mixture_value(IR._addressed_rng(rng, _mixture_width(d), index), d, prior)
end

@inline function _mixture_codec(rng, d)
    IR._check_weighted_serviceability(rng)
    width = _mixture_width(d)
    weights = Distributions.probs(d)
    components = Distributions.components(d)
    # Pass a pair by value. This avoids two device allocations and copies.
    if length(components) == 2 && weights isa Vector
        total = IR._weight_total_cpu(weights)
        scale = _categorical_scale(total)
        boundaries = (Float64(weights[1]) * scale, total * scale)
        pair = ntuple(i -> _distribution_codec(components[i], rng.device), Val(2))
        return IR._MixtureCodec(pair, boundaries, width)
    end
    device = IR.MLDataDevices.get_device(weights)
    if device === nothing || device isa IR.MLDataDevices.CPUDevice
        _, host = IR._fold_weights_cpu(weights)
        cumulative = IR._transfer_array(rng.device, host)
    else
        _, _, _, cumulative = _prepare_categorical(rng, d.prior)
    end
    codecs = map(c -> _distribution_codec(c, rng.device), components)
    return IR._MixtureCodec(IR._transfer_array(rng.device, codecs), cumulative, width)
end

function IR.rand_next(
    rng::IR._ScalarUniformGenerators,
    d::_Mixture{T},
    dim1::Integer,
    dims::Integer...;
    threaded::Bool = false,
) where {T<:_FloatType}
    codec = _mixture_codec(rng, d)
    destination = IR._allocate_draw_array(rng.device, T, (dim1, dims...))
    return IR._fill_prevalidated!(rng, destination, threaded, codec)
end

@inline IR._randset_aliases(destination, d::_Mixture{<:_FloatType}) =
    IR._arrays_mightalias(destination, Distributions.components(d)) ||
    IR._arrays_mightalias(destination, Distributions.probs(d))

function IR.rand_next!(
    rng::IR._ScalarUniformGenerators,
    d::_Mixture{T},
    destination::AbstractArray{T};
    threaded::Bool = false,
) where {T<:_FloatType}
    IR._check_fill_device(rng, destination)
    IR._randset_aliases(destination, d) &&
        throw(ArgumentError("the destination shares memory with the mixture parameters"))
    return IR._fill_prevalidated!(rng, destination, threaded, _mixture_codec(rng, d))
end
