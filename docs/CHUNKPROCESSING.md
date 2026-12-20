# Experimental filter backend contract

Target qim3d `af59c52` plus this integration on `chunkProcessingBackend`
and the 20 December 2026 ChunkProcessing working tree based on `81f978d`,
**including** its uncommitted `array-filters.md` implementation. Use the
matching whole-array Python adapter and library. See the
[binding requests](CHUNKPROCESSING_REQUIREMENTS.md) for numerical gaps
and the [coverage review](CHUNKPROCESSING_COVERAGE.md) for the broader
inventory at an earlier pin.

Use the adapter and library from the same pin. ABI v1 alone does not
identify the scalar bindings. Earlier benchmarks refer to older releases.

## Selection and failure policy

Keep [the existing entry points](../qim3d/filters/_common_filter_methods.py).
Threshold, neighborhood filters, Gaussian, Sobel, the background filter
and all six `qim3d.morphology` operations participate. Classes and
pipelines share the same computational paths. Read
`QIM3D_BACKEND` at call time. No public backend argument, package dependency,
filter state or pipeline change. Like StackProcessing's KernelBackend, decide
before handing off storage and provide a strict comparison mode.

| Mode | Eligible request | Unsupported request | Missing adapter, library or ABI |
|---|---|---|---|
| unset or `auto` | ChunkProcessing | original | original |
| `original` | original | original | no probe |
| `require` | ChunkProcessing | NotImplementedError | RuntimeError |

An unknown mode raises ValueError. Existing size/footprint validation comes
first. Keep debug logging for native hits and auto fallback reasons. Load
`bindings.python._native` from the developer's Python path only on demand,
calling `load(CHUNKPROCESSING_LIB)` once per configured path. Require a matching generic
scalar release. Treat an incomplete library as unavailable
before allocating a result. An older
matched pair can still execute its supported subset. Treat a plan
constructor's ValueError as an unsupported argument before handing over
image storage. Propagate allocation and execution exceptions,
including native status errors. A failed operation may have written part of
a supplied output. Discard it. Never retry. Verify actual ABI entry in tests
and benchmarks, since even a successful numerical comparison can hide fallback.

Import SciPy only on the reference path. Keep Dask and scikit-image
imports inside the calls that use them. A fresh process must be able to
import filters and morphology and execute compatible calls with SciPy
blocked. Other qim3d modules and fallback paths still need SciPy.

## Operation contracts

Borrow exact NumPy ndarrays in native-endian, aligned, C-contiguous
storage. Accept read-only inputs. Preserve logical shape including singleton
axes. Exclude negative strides, subclasses (including memmap), swapped bytes,
unaligned data, strided slices, transposes and F-only arrays. Keep dtype
metadata on the reference path. A post-integration probe showed that
SciPy 1.18.1 drops custom UInt16 dtype metadata on a new maximum result
while an allocation using the source dtype retains it. This narrows the plain-array
subset to preserve observable behavior. A positive offset
into valid contiguous storage is fine. Never coerce, transpose or repack.
The caller guarantees valid backing storage, no concurrent mutation and
exclusive output access for the synchronous call. Retain owners until return.
Rust receives active lengths and keeps no pointers. No internal worker pool.

### Whole-array selection

The supported integer types are signed and unsigned 8, 16 and 32 bit.
ChunkProcessing selects each compiled specialization. Use the private
explicit-handle equivalents of its generic Python functions below.
The source stays borrowed. Allocate only the final destination and the
specified scratch. Check unsupported options before allocation.

* `Threshold(threshold)(input)` uses `threshold_into(lib, src, level, out)`
  for ranks 1–4 including empties. Integer arrays accept in-range Python
  ints and exactly integral Python floats, including scalar Otsu results.
  Convert only the latter scalar privately. Bool accepts bool and 0/1.
  Float32/64 accept finite in-range Python float levels and small Python
  ints exactly representable in the source precision. Leave NumPy scalars,
  broadcasting and unverified promotions on NumPy. Preserve the stored
  parameter, strict greater-than and direct canonical NumPy bool output.
  StackProcessing retains inclusive byte masks. No scratch.
* `maximum`, `minimum` and `median` retain
  `(volume, size=None, footprint=None, dask=False, chunks="auto", **kwargs)`
  and their wrapper classes. Missing size and footprint raise RuntimeError
  in functions and ValueError at construction. For one scalar or per-axis
  positive integer size, or one nonempty Boolean footprint of matching
  rank, use `median_plan(lib, dtype, ...)` or
  `grey_plan(lib, kind, dtype, ...)` then `plan.apply_into(src, out)`.
  Plans take `size`, `footprint`, integer `origin`, `mode` and `cval`.
  Rebuild offsets from the current footprint each call. Check anchor
  floor(size/2) + origin inside each axis. Even medians take the upper
  middle vote. Include exterior votes on real singleton axes. Preserve
  SciPy's warnings for simultaneous size and footprint via fallback.
  Keep direct centered size-three extrema and odd median fast paths
  where equivalent. Explicitly request reflection despite the standalone
  median's faster zero default. Single extrema have no pixel scratch.
  Median needs one typed sample per vote. Plans use O(votes) metadata.
* `qim3d.morphology.{dilate,erode,opening,closing,white_tophat,black_tophat}`
  keep `(volume, kernel, method="scipy.ndimage", **kwargs)`, existing
  conversion and 3D validation. The historical method name selects the
  same semantics under all backends. Use `grey_plan` with the corresponding
  operation, including dilation's reversed offsets. Keep upper/lower
  top-hat subtraction in the original dtype. Boolean hats use XOR with
  opening or closing in the destination. Compound scratch is bounded by
  the active depth span in XY planes or a row cache on thin volumes.
* `filters.tophat(volume, dask=False, **kwargs)` estimates the background.
  For a 3D integer volume and integer ball radius, opening gives the dark
  background and closing gives the bright background by complement
  duality. For dark floating inputs subtract the native white top hat
  from the source into the same result buffer to preserve rounding.
  Keep invalid inversion, Boolean subtraction and unusual radius behavior
  on the original path. Check `operations.remove_background` end to end.
* `sobel(vol, dask=False)` and `Sobel` use
  `sobel_magnitude_into(lib, src, out)` on Float32/64 with the actual
  rank. Unnormalized reflected differences give interior ramp magnitude
  8 in 2D and 32 in 3D. No directional images. Compare with original
  typed SciPy directions and NumPy magnitude at absolute and relative
  tolerances of 1e-5 (Float32) or 1e-10 (Float64). Keep integers on SciPy.
* `gaussian(volume, sigma, dask=False, chunks="auto", **kwargs)` and
  `Gaussian` use `gaussian_zyx_into(lib, src, sigma, out, radius=radius, mode=mode, cval=cval)`
  (the explicit-handle implementation of `gaussian_into`) for integer
  and supported floating images. Accept scalars or one Python number per
  input axis in array order, order zero, finite
  nonnegative sigma and optional explicit integer radii. For custom
  truncation compute floor(truncate × sigma + 0.5) on active axes.
  Explicit radius takes precedence. Selected axes must retain the
  original pass order. Set unselected sigmas to zero.
  Skip axes at sigma ≤ 1e-15, preserve fresh output for identity and
  store the original dtype after each active Z, Y, X pass. Default
  radius is floor(4 × sigma + 0.5). Use ZYX passes with
  Float64 fused multiply-add at every radius. Check native fixtures
  exactly, preferring their `fused` values. For comparisons with SciPy
  allow one intensity level per active filtering pass, zero relative
  tolerance. A normalized smoothing pass does not amplify existing
  error, but truncation can introduce another one-level difference.
  This is a test budget for integer Gaussian only. Preserve exact
  identities, boundaries, masks and rank statistics. A downstream
  threshold can change a decision near its cutoff. Scratch is at most two
  XY planes plus taps. The numerical evidence is specific to the
  [tested build](CHUNKPROCESSING_RESULTS.md).

Spatial calls require nonempty 2D or 3D inputs (3D for morphology and
background estimation), Dask off and half-sample reflection by default.
Neighborhoods, grayscale morphology and Gaussian support reflect, nearest,
mirror, wrap and constant. Use finite representable constants, integral
for integer rank filters. Allow `output=None` or a writable,
disjoint ndarray with the same shape, dtype and storage constraints.
Return it by identity. Fall back in auto for aliases, other modes,
unsupported footprints, keywords and conversions.
Keep Boolean results canonical, including logical true from noncanonical
input bytes. No repacking or halo copies.

For the direct 3D fast paths borrow YX through singleton-Z source and
output views. General plans and Sobel receive the original rank. Return the original 2D destination. Extrema repeat the same plane
and median ignores the extra axis. Set Gaussian Z sigma to zero and
prepend zero to explicit YX radii. Filtering an artificial axis could
change integer results and require an extra scratch plane. Two active
axes need one plane, which is the size of the 2D image. Threshold retains
its original rank.

Float32 and Float64 spatial calls require an additional compatibility
check until the binding can handle exceptional values like SciPy.
After checking parameters, storage and library availability, use scalar
reductions without a temporary image. Decline NaNs, infinities, negative
zero (including a constant rank-filter exterior that converts to
negative zero) and Gaussian values too large for safe Float64 pair sums. These
extra reads trade memory bandwidth for compatibility. Never scan data
when the library is absent or for integer, Boolean or threshold calls.
Compare finite extrema and median exactly. For normalized Gaussian
fixtures use absolute and relative tolerances of 1e-6 for Float32 and
1e-10 for Float64. Check output dtype, shape, skipped axes, immutability,
pointer identity and dispatch separately.

Verify actual native calls for every eligible dtype, source and destination
addresses, bitwise input preservation, the numerical rules above, partial
failure propagation, invalid calls, strict rejection, fallback, saved
pipeline results and classes. Test physical edges and singleton axes.
The qim3d interface takes whole volumes only.

### Automatic selection for dense neighborhoods

The first integrated UInt16 measurements showed a crossover between
5³ and 6³ for maximum and a slowdown at 7³ for opening. General plans
enumerate every offset, whereas the original implementation separates
rectangles into axis passes. Until the binding specializes dense
rectangles, use the reference path in auto for full extrema and
morphology supports above 125 entries. This provisional heuristic
extrapolates the measured crossover to other rectangular shapes and
types. It does not apply to sparse footprints or median. Keep all valid
sizes available in require mode. Test the decision before plan creation.

### Private correlation benchmark

Measure `correlate_into(lib, src, weights, out)` against
`ndimage.correlate(src, weights, mode="constant", cval=0, output=dst)`.
Use finite C-order Float32 ZYX input and normalized asymmetric 3³ taps,
one call, no pixel scratch and a disjoint caller-owned destination.
For inputs in [-1,1] use the upstream bound
|error| ≤ 1e-6 + 1e-6 |Float64 reference| for Float32 rounding.
This benchmark adds no public API.

## Dask and verification

Keep the existing `da.from_array(..., chunks=chunks)` when needed and
`.compute()` for all four Dask spatial filters. dask-image maximum uses
`map_overlap` with real neighboring blocks, boundary "none" and local SciPy
handling physical edges. Expanded blocks and trimming can cost additional
memory. Calling a dense native filter per independent block without overlap
would create false borders. Keep the original Dask execution path.

Baseline the existing pytest filters. Add independent exact comparisons,
shared hand fixtures, boundary impulses, odd shapes, singletons, empties,
dtype and layout exclusions, alias and guard checks, actual source and
destination addresses, allocation checks, both validation errors, kwargs,
missing library, failure after a write, Dask seams, pipeline order and saved
object identity across repeated calls. Keep native tests opt-in. Time a
release build separately and verify complete results before reporting.

## Local reproduction and status

The native filter routes are implemented in
[`_chunkprocessing.py`](../qim3d/filters/_chunkprocessing.py). Only their
computational calls change. No new import for users. The optional module
is currently a private namespace in the external source tree. Use a
trusted matching checkout and an absolute library path. Start a fresh
process after replacing an adapter or rebuilding a library at the same path.

From the qim3d root, with the project test dependencies installed and a
64-bit Rust toolchain for the optional build, run the following in a POSIX
shell. Use `python -B` or the environment variable below to prevent bytecode
writes to the external checkout.

```sh
python -m pytest -q tests/filters tests/morphology tests/operations/test_operations.py
cp_root="$(cd ../ChunkProcessing && pwd)"
out="$(mktemp -d)"
cargo build --manifest-path "$cp_root/Cargo.toml" --locked --release \
    -p chunkprocessing-ffi --target-dir "$out/rust"
case "$(uname -s)" in
  Darwin) asset=libchunkprocessing_ffi.dylib ;;
  Linux) asset=libchunkprocessing_ffi.so ;;
  *) asset=chunkprocessing_ffi.dll ;;
esac
export CHUNKPROCESSING_LIB="$out/rust/release/$asset"
export PYTHONPATH="$cp_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
QIM3D_BACKEND=auto QIM3D_TEST_NATIVE=1 python -m pytest -q tests/filters tests/morphology tests/operations/test_operations.py
QIM3D_BACKEND=require QIM3D_TEST_NATIVE=1 python -m pytest -q tests/filters/test_chunkprocessing_native.py tests/filters/test_filters.py tests/morphology tests/operations/test_operations.py
python -m scripts.benchmark_chunkprocessing > "$out/measurements.jsonl"
```

The [paired benchmark](../scripts/benchmark_maximum_calls.py) compares
the first five public filters with unmodified qim3d using `--filters`. Without
that flag it isolates maximum call overhead on macOS or Linux. This
second mode requires `cc` to compile a temporary no-op function against
the upstream header. It uses the same GIL-releasing ctypes interface as
the adapter. Run after the exports above.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
git show 6bebbc4:qim3d/filters/_common_filter_methods.py > "$out/original.py"
git show 6bebbc4:qim3d/morphology/_common_morphologies.py > "$out/morph.py"
python -B -m scripts.benchmark_array_filters "$out/original.py" "$out/morph.py" > "$out/array-filters.csv"
python -B -m scripts.benchmark_maximum_calls --filters "$out/original.py" > "$out/filters.csv"
for run in 1 2 3; do
    python -B -m scripts.benchmark_maximum_calls "$out/original.py" > "$out/maximum-$run.csv"
done
```

With those exports, `python script.py` tries compatible operations by
default. Set `QIM3D_BACKEND=original` for the control or
`QIM3D_BACKEND=require` for eligible workloads only. See
[compatibility and benchmark results](CHUNKPROCESSING_RESULTS.md).

## Packaging

Keep qim3d MIT. Ship no native binary, source copy or required dependency
in this experiment. Replace the developer namespace import with a lazy
import from a separately versioned ChunkProcessing wheel once available.
Test optional installation, missing and incompatible versions, rollback
and wheel-only installs without compilers on Windows, Linux and macOS
across supported Python versions. Keep an explicit compatibility matrix
for wheels, ABI and SciPy builds.

Follow ChunkProcessing's release checklist in its README and
docs/REVIEW.md. Before distribution confirm the proposed MPL-2.0 coverage,
contributor rights, matching source availability and license information
for each binary, including covered changes. Preserve qim3d's MIT notice
and upstream notices (including Gorpho/pygorpho attribution for morphology
parameters where applicable). Audit linked libraries and fixture provenance
separately. This experiment reads the shared fixtures in place.

## Migration assessment

| Candidate | Recommendation and equivalence gate |
|---|---|
| Maximum and minimum | Both centered size-three reductions showed large UInt16 gains. Validate other targets before promoting either. StackProcessing's pairwise maximum is a separate operation. |
| Threshold and histograms | Prefer NumPy for standalone masks. Evaluate merged block counts for integer histograms with exact bins and ties. Preserve subsampling, constant-image exceptions and scikit-image estimators. For [0,0,0,10,10,10] qim3d Otsu returns 0, the StackProcessing midpoint is 5. Intensity statistics select positive values after masking. |
| Median | Use the general plan for even sizes, footprints and singleton constant padding. Keep the reflected odd-cube fast path. |
| Morphology | Use full grayscale plans with flat footprints. StackProcessing's separate directional binary approximation has different support. Keep the 3D public contract. |
| Gaussian derivatives, Sobel and gradients | Use reflected unnormalized Float32/64 Sobel. Wait for typed integer overflow and square-root promotion. Derivative order, sign, smoothing factors and selected axes still matter. |
| Structure tensors, vectors and RGB | Preserve optional seeded noise, ascending eigenvalues, eigenvector choice and component-first (3,Z,Y,X) or (3,3,Z,Y,X) results. RGB overlay uses trailing channels. Never infer channels from extent three. Accept packed strides or separately retained component planes independently when designing future calls. No compulsory .NET packing. |
| Components and distances | Defer until seam equivalences across requested connectivity and deterministic public label IDs, counts, boxes and Python objects are tested. Watershed depends on full unsigned Euclidean distance to background. A bounded signed distance band changes that problem. |
| Resampling and interpolation | Investigate nearest and linear mapped blocks first. Match coordinate endpoints, extension and axis order in map_coordinates. Higher orders may require a global spline prefilter. Budget inverse-mapped source coverage before promising bounded streaming. |

The background for the cross-client examples is in ChunkProcessing
spec/README.md and docs/INVENTORY.md. Keep metadata, warnings, saved
results, orchestration, I/O and object construction in qim3d. The
[next binding requests](CHUNKPROCESSING_REQUIREMENTS.md) are deliberately
limited to kernels with an identifiable use or measurement.
