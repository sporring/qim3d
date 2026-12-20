# Experimental filter backend contract

See the [coverage review](CHUNKPROCESSING_COVERAGE.md) and
[binding requests](CHUNKPROCESSING_REQUIREMENTS.md) for the later check
of ChunkProcessing `63de1e4`, including the path to replacing SciPy calls.

The batched maximum benchmark on 20 December 2026 used qim3d 1.7.0 at
`5eea56b17fb852b696d84f0b35d14d87022f40a1` plus this change on
`chunkProcessingBackend`, ChunkProcessing
`75ed4717f80c6376bf021c97978085094ee02da0` on `main` and StackProcessing
`597b5a66010c9bdd5abf0784d4d67d7f027ea151` on `chunkProcessingBackend`.
Use the Python adapter and library from the same pin. ABI v1 alone
does not identify the batched bindings.

## Selection and failure policy

Keep [the existing entry points](../qim3d/filters/_common_filter_methods.py).
Only Threshold and maximum (including Maximum) participate. Read
`QIM3D_BACKEND` at call time. No public backend argument, package dependency,
filter state or pipeline change. Like StackProcessing's KernelBackend, decide
before handing off storage and provide a strict comparison mode.

| Mode | Eligible request | Unsupported request | Missing adapter, library or ABI |
|---|---|---|---|
| unset or `original` | original | original | no probe |
| `auto` | ChunkProcessing | original | original |
| `require` | ChunkProcessing | NotImplementedError | RuntimeError |

An unknown mode raises ValueError. Existing size/footprint validation comes
first. Keep debug logging for native hits and auto fallback reasons. Load
`bindings.python._native` from the developer's Python path only on demand,
calling `load(CHUNKPROCESSING_LIB)` once per configured path. A plane-only
adapter or library is unsupported for maximum. Adapter `NotImplemented` is a preflight
decline only. Propagate allocation, validation and execution exceptions,
including native status errors. A failed operation may have written part of
a supplied output. Discard it. Never retry. Verify actual ABI entry in tests
and benchmarks, since even a successful numerical comparison can hide fallback.

## Operation contracts

Borrow exact NumPy ndarrays in native-endian, aligned, C-contiguous UInt16
storage. Accept read-only inputs. Preserve logical shape including singleton
axes. Exclude negative strides, subclasses (including memmap), swapped bytes,
unaligned data, strided slices, transposes and F-only arrays. Keep dtype
metadata on the reference path. A post-integration probe showed that
SciPy 1.18.1 drops custom UInt16 dtype metadata on a new maximum result
while the adapter's empty_like retains it. This narrows the plain-array
subset to preserve observable behavior. A positive offset
into valid contiguous storage is fine. Never coerce, transpose or repack.
The caller guarantees valid backing storage, no concurrent mutation and
exclusive output access for the synchronous call. Retain owners until return.
Rust receives active lengths and keeps no pointers. No internal worker pool.

### Threshold

`Threshold(threshold: float, *args, **kwargs)(input)` uses
`input > self.threshold`. Preserve the parameter verbatim, class attributes
and the original comparison for every decline, including array broadcasting,
fractional values, NumPy scalars, bool and out-of-range levels. The native
subset is a Python int in [0,65535] and rank 1–4, including empty spans.
Call `threshold(lib, input, level)`. One `cp_v1_threshold` with inclusive flag
0 writes exactly N canonical bytes (0 or 1) into the new NumPy bool result.
No halo, scratch image, UInt8 intermediate or cast. StackProcessing uses
inclusive comparison and byte masks. Statistical `operations.threshold`
is independent. Dask array comparison stays lazy.

### Neighborhood maximum

`maximum(volume, size=None, footprint=None, dask=False, chunks="auto", **kwargs)`
delegates to `scipy.ndimage.maximum_filter(volume, size, footprint, **kwargs)`
on the eager path. `Maximum(size=None, footprint=None, *args, **kwargs)(input)`
already calls maximum. Missing size and footprint raise RuntimeError in the
function and ValueError at construction.

Call `maximum(lib, volume, 3, output=output)` for nonempty rank 3, Python
int 3, no footprint, Dask off, only optional `mode="reflect"`, integer
`origin=0` and `output` (None or a matching, writable, disjoint array under
the same storage rules). Reject unsupported options before allocation. Send
other modes, axes, cval, output dtypes, aliases including partial overlap,
incompatible arrays and invalid kwargs to SciPy in auto mode. Preserve its
warnings, errors and output identity. Input remains immutable except for
explicit aliasing handled by the original implementation.

Exact centered 3×3×3 maximum over ZYX. Half-sample reflection repeats the
edge at radius one so clipping gives the same maximum, including length-one
axes. Internal planes read real neighbors. Keep the existing adapter
call. Its `maximum_u16_into(lib, src, out)` must issue exactly one
`cp_v1_maximum_volume_u16(Z, Y, X, src_address, N, dst_address, N)`.
Require the actual input and final output addresses, element counts and
no calls to the old plane kernel. Rust validates the complete spans
before writing. Extra pixel storage is 2N bytes for a fresh result and
zero for a supplied destination. No assembled halo or image-sized scratch.

For independent owners the binding also exposes
`maximum_u16_slabs_into(lib, shape_zyx, slabs, z_start, out)`. Verify one
call for each nonempty output group including the short tail, borrowed
addresses for adjacent (Z origin, 3D slab) pairs of unequal depth,
clipped physical edges, and rejection of missing internal coverage before
mutation. Keep scheduling outside this adapter. No change to public Dask
execution or new public stream API.

Test the function, class and repeated pipeline, disjoint destination
guards, plane-only fallback and strict rejection, and status failure after
a partial write. Measure warm Python dispatch with a preallocated output
and a same-signature native no-op. Time the real computation separately
and verify entire outputs before accepting timings.

### Gaussian and convolution investigation

`gaussian(volume, sigma, dask=False, chunks="auto", **kwargs)` and
`Gaussian(sigma, *args, **kwargs)(input)` stay on
`ndimage.gaussian_filter(volume, sigma, **kwargs)` or dask-image.
No Python Gaussian binding at this pin. Proposed
`gaussian_zyx_into(src, sigma, radius, out, workspace)` uses ZYX reflect,
two XY planes of scratch, same-type UInt16 or Float32 output, double taps
and accumulation with output precision after each axis. See the
[requirements](CHUNKPROCESSING_REQUIREMENTS.md) for exclusions and tests.

No matching fixed 3D filter in qim3d. Benchmark only
`convolve_plane_into(lib, depth, z, window, weights, out)` against
`ndimage.correlate(src, weights, mode="constant", cval=0, output=dst)`.
Use finite C-order Float32 ZYX input and asymmetric 3³ taps with bounded
sums. Supply ascending clipped (index, YX view) pairs and a disjoint
writable output plane. One call per plane, 4N output bytes, bounded
descriptors, no pixel scratch. Preserve orientation. Require identity and
propagate all failures. For normalized signed taps and inputs in [-1,1],
use the upstream Float32 bound |error| ≤ 1e-6 + 1e-6 |Float64 reference|
to allow accumulation rounding and cancellation near zero. Use the same
bound against SciPy for the reviewed Float32 Gaussian fixtures. No tolerance
for integers, masks or exactly representable hand cases. No general
nonfinite or unbounded-data claim.

## Dask and verification

Keep the existing `da.from_array(..., chunks=chunks)` when needed and
`.compute()` for Dask maximum and Gaussian. dask-image maximum uses
`map_overlap` with real neighboring blocks, boundary "none" and local SciPy
handling physical edges. Expanded blocks and trimming can cost additional
memory. Calling a dense native filter per independent block without overlap
would create false borders. A future task should own a valid output box,
borrow adjacent chunks (including diagonals), retain them through completion
and let Dask alone schedule tasks. Batch enough planes to amortize dispatch.
Budget live owners, transfers, queued results and scratch separately. An
eager result still needs full storage.

Baseline the existing pytest filters. Add independent exact comparisons,
shared hand fixtures, boundary impulses, odd shapes, singletons, empties,
dtype and layout exclusions, alias and guard checks, actual source and
destination addresses, allocation checks, both validation errors, kwargs,
missing library, failure after a write, Dask seams, pipeline order and saved
object identity across repeated calls. Keep native tests opt-in. Time a
release build separately and verify complete results before reporting.

## Local reproduction and status

Threshold and maximum are implemented in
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

For the [maximum call benchmark](../scripts/benchmark_maximum_calls.py),
also use a C compiler (`cc`) on macOS or Linux. The driver compiles
temporary no-op functions against the pinned upstream header and imports
the reference plane loop from ChunkProcessing's benchmarks. Run from
this checkout after the exports above.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
git show 6bebbc4:qim3d/filters/_common_filter_methods.py > "$out/original.py"
for run in 1 2 3; do
    python -B -m scripts.benchmark_maximum_calls "$out/original.py" > "$out/maximum-$run.csv"
done
```

With those exports, `QIM3D_BACKEND=auto python script.py` tries both
operations in an unchanged script. Use `original` for the control. Use
`require` for eligible workloads only. Existing 2D floating-point examples
are intentionally unsupported by Rust. All other filter families continue
to run on their usual implementations in every mode. See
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
| Maximum and minimum | First pursue the measured UInt16 maximum path. Minimum can use the same borrowed neighborhoods with a different reduction and verified edge handling. StackProcessing's pairwise maximum is a separate operation. |
| Threshold and histograms | Prefer NumPy for standalone masks. Evaluate merged block counts for integer histograms with exact bins and ties. Preserve subsampling, constant-image exceptions and scikit-image estimators. For [0,0,0,10,10,10] qim3d Otsu returns 0, the StackProcessing midpoint is 5. Intensity statistics select positive values after masking. |
| Median | Test a reflected odd cube first. A singleton 7 stays 7 with side three in qim3d. A zero-padded median yields 0. Preserve origin, even-size rank choice, footprint and destination dtype. |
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
