# Experimental filter backend contract

The generic whole-array adapter targets ChunkProcessing `4df8344` and
qim3d `b8a39d1` plus this change on `chunkProcessingBackend`. See the
[binding requests](CHUNKPROCESSING_REQUIREMENTS.md) for numerical gaps
and the [coverage review](CHUNKPROCESSING_COVERAGE.md) for the broader
inventory at an earlier pin.

Use the adapter and library from the same pin. ABI v1 alone does not
identify the scalar bindings. Earlier benchmarks refer to older releases.

## Selection and failure policy

Keep [the existing entry points](../qim3d/filters/_common_filter_methods.py).
Threshold, maximum, minimum, median and Gaussian participate, including
their function and class entry points. Read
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
scalar release. Treat older adapters and incomplete libraries as unavailable
before allocating a result. Propagate allocation, validation and execution exceptions,
including native status errors. A failed operation may have written part of
a supplied output. Discard it. Never retry. Verify actual ABI entry in tests
and benchmarks, since even a successful numerical comparison can hide fallback.

Import SciPy only on the reference path. Keep Dask and scikit-image
imports inside the calls that use them. A fresh process must be able to
import the filters and run the five native routes without importing SciPy.
Sobel still needs SciPy and must decline strict execution. Top hat uses
scikit-image independently. The package as a whole still needs SciPy.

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
  in functions and ValueError at construction. For integer, supported
  floating or Boolean data, use `maximum_into(lib, src, out)` and `minimum_into(lib, src, out)`
  for centered size 3. Clipping is equivalent to repeating the edge for
  these extrema. Use `median_into(lib, src, size//2, out, mode="reflect")` for odd
  Python integer sizes 1–63. Require no footprint and integer origin zero.
  Extrema have no scratch. Median uses size raised to the number of
  nonsingleton axes in typed scratch elements. Repeated reflected votes
  on singleton axes do not change the odd median. Explicit reflection
  preserves qim3d's edges even if the binding default changes. It can
  take longer than the standalone zero default with the same scratch.
  For an explicit SciPy `mode="constant"` with omitted or numeric zero
  `cval`, use `mode="zero"` only when all original axes have length > 1.
  Otherwise keep SciPy's full count of exterior votes.
* `gaussian(volume, sigma, dask=False, chunks="auto", **kwargs)` and
  `Gaussian` use `gaussian_zyx_into(lib, src, sigma, out, radius=radius)`
  (the explicit-handle implementation of `gaussian_into`) for integer
  and supported floating images. Accept scalars or one Python number per
  input axis in array order, order zero, finite
  nonnegative sigma, truncate 4 and optional explicit integer radii.
  Skip axes at sigma ≤ 1e-15, preserve fresh output for identity and
  store the original dtype after each active Z, Y, X pass. Default
  radius is floor(4 × sigma + 0.5). Use the reflected ZYX kernel with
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

All four spatial filters require nonempty 2D or 3D inputs, Dask off, default
axes and half-sample reflection by default. Allow `output=None` or a writable,
disjoint ndarray with the same shape, dtype and storage constraints.
Return it by identity. Fall back in auto for aliases, other modes,
footprints, unsupported keywords and conversions.
Keep Boolean results canonical, including logical true from noncanonical
input bytes. No repacking or halo copies.

For 2D spatial calls borrow YX through singleton-Z source and output
views. Return the original 2D destination. Extrema repeat the same plane
and median ignores the extra axis. Set Gaussian Z sigma to zero and
prepend zero to explicit YX radii. Filtering an artificial axis could
change integer results and require an extra scratch plane. Two active
axes need one plane, which is the size of the 2D image. Threshold retains
its original rank.

Float32 and Float64 spatial calls require an additional compatibility
check until the binding can handle exceptional values like SciPy.
After checking parameters, storage and library availability, use scalar
reductions without a temporary image. Decline NaNs, infinities, negative
zero and Gaussian values too large for safe Float64 pair sums. These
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

The five filter routes are implemented in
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
python -m pytest -q tests/filters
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
QIM3D_BACKEND=auto QIM3D_TEST_NATIVE=1 python -m pytest -q tests/filters
QIM3D_BACKEND=require QIM3D_TEST_NATIVE=1 python -m pytest -q tests/filters/test_chunkprocessing_native.py
python -m scripts.benchmark_chunkprocessing > "$out/measurements.jsonl"
```

The [paired benchmark](../scripts/benchmark_maximum_calls.py) compares
all five public filters with unmodified qim3d using `--filters`. Without
that flag it isolates maximum call overhead on macOS or Linux. This
second mode requires `cc` to compile a temporary no-op function against
the upstream header. It uses the same GIL-releasing ctypes interface as
the adapter. Run after the exports above.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
git show 6bebbc4:qim3d/filters/_common_filter_methods.py > "$out/original.py"
python -B -m scripts.benchmark_maximum_calls --filters "$out/original.py" > "$out/filters.csv"
for run in 1 2 3; do
    python -B -m scripts.benchmark_maximum_calls "$out/original.py" > "$out/maximum-$run.csv"
done
```

With those exports, `python script.py` tries the five operations by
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
| Median | Reflected odd cubes are integrated. SciPy counts constant padding on singleton axes, which the current native zero mode ignores. Preserve origin, even-size rank choice, footprint and destination dtype. |
| Morphology | Keep SciPy grayscale footprints. For a central impulse in a 3³ binary image, a centered cube of side 3 reaches 27 sites. ChunkProcessing's radius-one directional approximation reaches 8 (signed lengths along +X, −Y and +Z with zero exterior). Even binary results differ. |
| Gaussian derivatives, Sobel and gradients | Start only after Gaussian parity. Derivative order, sign, smoothing factors, selected axes and overflow before square root matter. The 3D unit X ramp gives center magnitude 32 in qim3d versus 2 in the StackProcessing comparison. A zero-padded correlation alone cannot replace this. |
| Structure tensors, vectors and RGB | Preserve optional seeded noise, ascending eigenvalues, eigenvector choice and component-first (3,Z,Y,X) or (3,3,Z,Y,X) results. RGB overlay uses trailing channels. Never infer channels from extent three. Accept packed strides or separately retained component planes independently when designing future calls. No compulsory .NET packing. |
| Components and distances | Defer until seam equivalences across requested connectivity and deterministic public label IDs, counts, boxes and Python objects are tested. Watershed depends on full unsigned Euclidean distance to background. A bounded signed distance band changes that problem. |
| Resampling and interpolation | Investigate nearest and linear mapped blocks first. Match coordinate endpoints, extension and axis order in map_coordinates. Higher orders may require a global spline prefilter. Budget inverse-mapped source coverage before promising bounded streaming. |

The background for the cross-client examples is in ChunkProcessing
spec/README.md and docs/INVENTORY.md. Keep metadata, warnings, saved
results, orchestration, I/O and object construction in qim3d. The
[next binding requests](CHUNKPROCESSING_REQUIREMENTS.md) are deliberately
limited to kernels with an identifiable use or measurement.
