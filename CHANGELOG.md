# Changelog

All notable changes to this project are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.0.5 - Unreleased

## 0.0.4 - 2026-12-19

### Breaking changes

Downstream packages that support both releases can set
`PureRNGs = "0.0.3, 0.0.4"` in `[compat]` after testing.

- The optional Distributions extension now requires Distributions 0.25.126
  or later in the 0.25 series for one-sided and equal-bound truncation.
- PrecompileTools 1.0.1 or later in the 1.x series is required to precompile
  Functors 0.5.5, a dependency of MLDataDevices.

### Added

- `rand_next`, `rand_next!`, and `rand_at` now sample `MixtureModel` with one
  concrete supported continuous univariate component type. Each draw consumes
  a categorical label and one component span. CUDA fills select labels on the device.
- The same methods sample truncated Normal, LogNormal, Exponential, Laplace,
  Pareto, and Rayleigh laws on narrow intervals and in either tail.
  The parent stream advances a fixed distance even when a draw needs retries.

## 0.0.3 - 2026-11-20

### Breaking changes

Downstream packages that support both releases can set
`PureRNGs = "0.0.2, 0.0.3"` in `[compat]` after testing.

- The same seed can give different `Beta`, `TDist`, `InverseGamma`, and
  `Float32` `Dirichlet` samples. The fixes preserve representable tails and
  small weights. Update exact-value fixtures for these distributions. The
  primitive bits, child keys, and parent stream consumption stay the same.
- Scalar `rand_next` and `rand_at` now reject an array population on the
  wrong backend. Place the array on the generator's backend. Ranges and
  inline `isbits` static arrays remain device-agnostic.
- In-place `MvNormal` draws reject destinations that overlap the covariance
  matrix. CUDA sampling also checks overlapping views and gather-index storage.
  Use separate storage, or use the replacement returned by `randset!!`.
- In-place ForwardDiff draws for fixed-map and Gamma-family distributions
  require the exact dual element type, including tag, precision, and partial
  count. Use `rand_next(rng, d, n)` to allocate a matching destination.
- For exhausted addressed ranges, `StreamExhausted.bits` reports the span
  through the last requested draw. Parallel CPU fills wait for all workers
  and report their failures in a `CompositeException`.
- Reactant rejects negative draw dimensions. Traced sampling rejects populations
  larger than `typemax(UInt64)`. Supply an explicit sample count when the
  population length fits `UInt64` but exceeds `typemax(Int)`.

### Changed

- Grouped CPU `Float32` normal fills decode native words across generator
  families and match scalar draws bit for bit. For ChaCha, limiting inlining
  trades some warm throughput for faster compilation of the grouped decoder.
- `splitrng` and `subrng` use native wide multiplication on the CPU for
  64-bit Philox and preserve the derived keys.
- Benchmark reports identify the loaded package and the harness separately.
  The regression script exits with code 2 for incomparable runs and code 1
  for a measured regression.
- The reproducibility guide clarifies the dense `MvNormal` guarantee. Batch
  and scalar draws use the same standard normals and continuation. Applying
  the covariance factor can round differently across batch sizes.

### Fixed

- Threaded fills protect packed Boolean storage. Uniform fills handle the
  highest native indices.
- Sampling without replacement, permutations, and multivariate draws honor
  offset axes. CPU StaticArrays fills accept offset and zero-dimensional
  destinations. Static batches also accept non-`Int` integer dimensions.
- A host scalar pick from a matching GPU array transfers only the selected
  element. Device kernels can index their resident populations directly.
- Addressed `MvNormal` draws accept large valid indices and check the full
  span, including for strides wider than 64 bits.
- Device `Dirichlet` draws accept wrapped host concentration arrays. Metal
  and Reactant preserve representable subnormal `Beta` draws.
- Gamma-family shape and scale derivatives retain finite tail values.
  Metal rescales `Float32` dual values and their partials in native precision.
- The particle-filter tutorial handles extreme finite `Float64` observations
  and keeps cumulative resampling weights nondecreasing. The sampling guide
  documents the 64-, 128-, and 192-bit integer-range mappings.

## 0.0.2 - 2026-11-17

### Breaking changes

- For pure generators, replace `Random.randperm`, `randcycle`, `shuffle`,
  and their in-place forms with the corresponding `_next` forms. Pass a
  `StatefulRNG` to keep using the standard methods.
- `subrng` rejects `Bool`, negative IDs, and IDs above `typemax(UInt64)`.
  Use integer purpose IDs in `0:typemax(UInt64)`. Valid IDs keep their streams.

### Added

- `StatefulRNG` supports external sampler engines and optional cached host state.
  `parent` returns the exact immutable generator.
- Integer purpose paths such as `subrng(root, chain, step, purpose)` derive
  successive child generators and validate every ID up front.
- `MLDataDevices.get_device` and `get_device_type` support generators.
  CUDA and AMDGPU device lookup resolves the active GPU at call time.
- Experimental `PCG4D` supports CPU and GPU draws with a 62-bit key and 64-bit
  counter. This mapping fails PractRand and BigCrush. Prefer Philox for
  practical use. PCG4D lacks Reactant support.

### Changed

- `Reactant.to_rarray` forwards placement keywords directly to the encoded RNG
  state.
- Scalar uniform draws through `StatefulRNG` reduce overhead for large external
  generator states.
- Aligned CUDA integer fills for `Philox4x32` and `Threefry4x32` use a single
  pass when the launch covers all output blocks.
- CUDA `Float32` normal fills use smaller tiles and scalar stores across
  generator families.
- Large CUDA weighted draws reuse the final cumulative weight as the total,
  saving one kernel launch and one device allocation.
- The particle-filter tutorial covers GPU batching, kernel fusion, and
  compilation and runtime measurements.

## 0.0.1 - 2026-10-01

Initial release.

### Added

- Unified `randgen!!`/`randset!!` adapters and uniform, normal, and exponential variants for pure and mutable generators, with native bulk fills and mutate-or-replace destinations.
- Immutable Philox, Threefry, and ChaCha generators with explicit continuation and purpose-based key derivation. Continuation functions return `(value, next_rng)`.
- Primitive, integer-range, and population sampling, including weighted sampling with replacement. Every draw kind reads one stream of bits at the generator's position.
- Fixed-work `Normal`, `Uniform`, `Exponential`, `LogNormal`, `Weibull`, `Rayleigh`, `Laplace`, `Logistic`, `Gumbel`, `Pareto`, `Frechet`, `Cauchy`, `TriangularDist`, `Bernoulli`, and `DiscreteUniform` draws, continuations, addressed draws, and fills, plus `Categorical` labels and in-place population sampling with `randsample!` and `randsample_next!`.
- CPU and CUDA array generation, with preview AMDGPU and experimental Metal support.
- Round-reduced `Philox4x32R7`, `Philox2x64R6`, `Philox4x64R7`, `Threefry4x32R12`, and `Threefry4x64R13`. The first four use the smallest round count that Salmon, Moraes, Dror, and Shaw (2011, Table 2) report as passing BigCrush for that shape; `Threefry4x64R13` uses one round more than that table's twelve, the reduced count in Random123's known-answer tests. The round count is a type parameter on every generator.
- `ChaCha` generators with a 256-bit key, 512-bit output blocks, and twelve rounds by default, with the `ChaCha8`, `ChaCha12`, and `ChaCha20` round-count aliases, on every backend including Reactant.
- A host-only `Random.AbstractRNG` bridge.
- `rngkey` and `rngposition` accessors, and constructors that rebuild a generator at a saved position.
- Array dimensions as one tuple, integer-range destination fills, and addressed draws over an index range.
- `rand_at(rng, range, i)` addresses a single integer-range draw.
- `WeightTable` for reusable weighted sampling preparation.
- `splitrng(rng, n; threaded=true)` derives large child vectors on all CPU threads. The children do not depend on the keyword.
- Optional Distributions, Enzyme, and Reactant integrations. Reactant array fills of any size trace, with no per-element constants in the compiled module.
- `StreamExhausted{R}`, thrown when a draw outruns the generator's stream. `R` is the generator type and the single `bits` field is the required span. It holds no generator value, because keeping one alive across the capacity check cost 10% to 12% per chained `Philox4x64` draw. Argument validation keeps throwing `ArgumentError`.
- PrecompileTools workloads for common core and Distributions calls.
- GitHub installation instructions, a workflow-led manual, CPU and GPU tutorials, and an exported API reference.
- Normal and exponential draws use an open midpoint lattice, so every exponential draw is strictly positive. CPU generators evaluate AS241 for normals; CUDA, AMDGPU, and Metal generators evaluate Giles' inverse error function, so host and device normals differ in the last few ulp.
- Generators carry their decoded output block, so consecutive scalar draws inside one block run the core once.
- Packed CPU fills for every linearly indexed destination, including views and reshapes, with fixed-shift group decoding for Philox4x32 `Float64`, normal, and exponential fills.
- CUDA fills with packed 16-byte stores and the device high-multiply for 64-bit Philox. CUDA and AMDGPU weighted sampling folds the weights on the device and selects by binary search. Metal does not run weighted sampling on the device.
- KernelAbstractions is a weak dependency, loaded by the GPU backend packages, so a CPU-only environment stays small.
- Draws of every signed and unsigned integer type from 8 to 128 bits, `Float16`, and `Complex` values, with normal draws for `Float16` and complex types and exponential draws for `Float16`. Integer ranges accept 128-bit element types; a range with more than 2^64 values reduces a 192-bit candidate. The 128-bit types run on the CPU only.
- `StatefulRNG` serves every `Random` element type, `Random.seed!(rng)` without a seed, `copy!`, `==`, and `hash`.
- Picks from collections: `rand_next`, `rand_at`, and `rand_next!` accept any array or range, a tuple, a string, a dict, or a set. A pick consumes what one `randsample_next` draw does. `StatefulRNG` picks from tuples, strings, dicts, and sets through the same law.
- `Char` draws, uniform over the Unicode scalar values as in `Random`.
- Permutations: `randperm_next`, `randcycle_next`, `shuffle_next`, their in-place forms, and `Random.randperm`, `randcycle`, `shuffle` and their in-place forms for pure generators. A permutation orders one uniform `UInt64` key per element, so it is the same on the CPU and on a GPU. `StatefulRNG` uses the same law.
- `randsample(...; replace = false)` samples without replacement: the leading elements of the shuffled population. With weights, it orders the population by `E / w` with one exponential draw `E` per element, which is successive sampling proportional to the remaining weights.
- `Gamma`, `Chisq`, `InverseGamma`, `Beta`, `TDist`, and `Dirichlet` draws. A Gamma draw reserves eight Marsaglia and Tsang candidates in a fixed span and continues on a child stream if all reject, without changing parent advancement. Shape gradients use the implicit derivative of the Gamma CDF with Enzyme, Mooncake, and ForwardDiff.
- `MvNormal` draws: `μ + L z` over the next standard normal draws, with continuation, addressed, matrix, and fill forms on every backend.
- Device permutations, shuffles, and samples without replacement stay on the device: runs of equal keys are ordered by a kernel instead of on the host. Device weighted sampling reads back only its validation results.
- A `WeightTable` of device weights folds on their device and serves generators there.
- ForwardDiff `Dual` parameters fill device arrays, and the Gamma shape derivative runs in device kernels.
- Enzyme differentiates device distribution fills with respect to their parameters, in forward and reverse mode, with the implicit shape derivative for the Gamma family.
- Reactant compiles scalar, continuation, and addressed `Gamma`, `Chisq`, `InverseGamma`, `Beta`, and `TDist` draws, with the rare child-stream fallback as a traced loop.
- Metal serves every generator, integer ranges, unweighted sampling, and `Float32` distributions, including the Gamma family, `Dirichlet`, and `MvNormal`. Only `Float64`, `ComplexF64`, 128-bit integers, weighted sampling, and `Categorical` stay off it.
- Mooncake and ForwardDiff extensions. Mooncake gives pathwise gradients through typed draws, fills, and every fixed distribution. Fixed distributions accept ForwardDiff `Dual` parameters, and a dual draw's value equals the primal draw.
- A StaticArrays extension: uniform, normal, and exponential `_next`, `_at`, and continuation fills accept static array types. A static array is the next `N` scalar draws, with no allocation, so GPU kernels can draw one per thread.
- A StatsBase extension: `sample`, `sample!`, `wsample`, and `wsample!` accept pure generators and draw what `randsample` does, and `samplepair` makes two range draws.
- Sampling, permutation, and pick errors state the values that broke the rule, for example `cannot draw 5 elements without replacement from a population of 3`.
- CUDA fills of 8- and 16-bit integers and `Float16`, and `Float16` normal and exponential fills, store 16 bytes per work item. On an A100 a 2^26 `UInt8` fill runs at 1015 GiB/s instead of 183, `UInt16` at 1176 instead of 292, and `Float16` at 715 instead of 145.
- `Threefry2x64R13`, the thirteen-round `Threefry2x64` that Salmon, Moraes, Dror, and Shaw (2011, Table 2) report as the smallest passing BigCrush. The evidence archive includes its package-specific BigCrush and PractRand runs.
- An internal engine interface through which a generator package outside PureRNGs can serve the distribution, normal, and exponential draws. `docs/dev/engine-interface.md` states the contract, which may change in any 0.0.x release. An engine can serve Dirichlet columns from its own bulk stream, as whole columns or as one log-gamma draw per element with a separate normalization, and it checks every span from unwrapped factors. The Gamma fallback reads an engine's child stream through one cursor hook instead of three public methods.
- `Dirichlet` draws, fills, and addressed draws accept ForwardDiff `Dual` shapes, with the implicit shape derivative. A dual draw's value equals the float draw.

### Changed

- Small device weighted samples use one kernel without a temporary threshold array. Large calls retain the two-kernel path to avoid increased synchronized latency. Values and stream advancement are unchanged.
- Standard `Random.rand`, `randn`, `randexp`, and their fills require a mutable generator. Pure generators use explicit continuations, addressed draws, or the unified `!!` adapters. Batch generation and fill kernels are unchanged.
- Primitive `rand_next`, `randn_next`, and `randexp_next` calls default to `Float64`, as in `Random`. A lone tuple is a population for `rand_next`. Use `rand_next(rng, Float64, dims)` instead of `rand_next(rng, dims)` when `dims` is a tuple.
- CUDA fills with partial packed stores retain cooperative execution. CUDA Dirichlet scheduling accounts for the column kernel's register-limited occupancy.
- Large CUDA weight tables use parallel accumulation with monotone, zero-preserving cumulative boundaries. Weighted selections can differ from the CPU through rounding. Primitive bits, parent advancement, and cached-table reuse are unchanged.
- Aligned Philox4x32 CPU `BitArray` fills write four generated blocks directly to packed storage, preserving bit order, tails, and threaded chunk ownership.
- CPU fills, allocating draws, sampling, and `splitrng(rng, n)` run serially by default, as `Random` does. Pass `threaded = true` to split a CPU fill across threads. Values are unchanged either way. Large fills that relied on the old threaded default run slower until they opt in.
- Allocating draws, addressed array draws, and allocating sampling now accept the `threaded` keyword.
- `threaded` is a typed `Bool` keyword. A non-`Bool` value throws a `TypeError` instead of an `ArgumentError`.
- Host Dirichlet fills allocate once per call instead of about three times per column, and run 25 to 40 % faster.
- Device Dirichlet fills with fewer columns than the device holds resident workitems draw one log-gamma component per workitem and normalize the columns afterwards. On an A100, 2^20 components in columns of 128 run 36 to 40 % faster and in columns of 513 run 58 to 59 % faster. CUDA reports its resident workitems. Other backends use the per-element form for every fill.

### Fixed

- Tiny positive weight totals are rescaled during preparation, preventing threshold underflow from biasing weighted samples. Cached draws keep their existing fast path.
- Gamma and inverse Gamma scaling preserves representable values when the standard draw underflows. Raw bits and parent advancement are unchanged.
- Large Gamma shape gradients use a central expansion instead of a recurrence that loses accuracy or stalls in floating-point arithmetic.
- Sparse `MvNormal` in-place CPU draws support their covariance storage and reject overlapping destinations.
- Batches of mutable static arrays use separate CPU objects instead of reinterpreting non-bits storage. Immutable bits-type batches retain their reinterpretation fast path.
- Beta device draws explicitly specialize their result type across the tiny-shape helper, avoiding dynamic calls with GPUCompiler 1.23.
- Dirichlet draws and fills accept resident device concentrations and views without copying them. Mismatched device storage is rejected before output writes.
- Tiny positive Beta and Dirichlet concentrations avoid overflowing log differences without changing parent advancement. The repair shares held bits across CPU, CUDA, Metal, and supported Reactant forms. Extreme-shape AD limits are documented separately.
- Metal array draws and fills reject Float64 Bernoulli parameters before writing, even though the result type is Bool.
- Sampling fills reject destinations that alias prepared weight storage or multivariate distribution parameters before writing.
- StaticArrays addressed draws preserve wide indices and check the complete draw span.
- Permutation fills check narrow destination index capacity before writing.
- Clarified fixed parent consumption versus Gamma child-stream rejection, finite-grid permutation bias, and empty no-replacement sampling consumption.
- A `Dirichlet` `rand_at` whose index times the component count passed 2^64 returned the draw at a wrapped address, and a Dirichlet fill whose span passed 2^64 takes reserved a wrapped span. Both now check the whole span and throw `StreamExhausted` past the stream end.
- `MvNormal` draws on Metal apply the covariance factor with a dense product. The in-place triangular product gave many-column draws different values on repeated calls, up to 0.23 away from the host transform.
