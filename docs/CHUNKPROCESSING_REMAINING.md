# What remains in the ChunkProcessing migration?

**Keep the direct SciPy dependency for now.** All 18 original ndimage
functions have a replacement for at least one input class. Int64 labeling
and linear slice sampling now run natively. The next step is to define
which inputs qim3d promises to handle without SciPy, including unsupported
filter layouts, dtype conversions and exceptional derivative inputs.

This is the active handover for the [broader inventory](CHUNKPROCESSING_REQUIREMENTS.md).
It covers image processing performed directly by qim3d. Dependencies of
other packages, user-supplied pipeline callbacks and new public APIs are
outside the removal decision. Keep whole-array calls and the current
Dask scheduling model. No streaming interface is requested.

## Public Python interface

The [current development build](CHUNKPROCESSING_WHEEL.md) ships as
`0.2.0.dev1`. qim3d requires numerical API revision 11 or later and
delegates native compatibility to `open_backend()`. The temporary
packed-mask check has been retired. Rust owns view, plane and histogram
types and SIMD dispatch.
Repeat consumer acceptance on Intel and AMD before making performance claims.
qim3d [discovers each installed format](CHUNKPROCESSING_STORAGE.md#independent-storage-discovery).
The storage bindings still expose their cached handles and bundled
paths through private APIs. A public loader that verifies the selected
asset would remove this dependency.

## Whole-array integration

The [v0.2.0 development checks](CHUNKPROCESSING_WHEEL.md#v020-development-verification)
cover revision 11 at `7942d17`, also pinned in the manual workflow.
The 3D structure tensor uses
descending native outputs with reversed eigenpair views to preserve
ascending order. Rust puts output after workspace. Python retains
its existing order, including for median, labeling, EDT and FFT plans.
No new Python operation is needed for this migration.
Keep the existing smoothed analysis, reflected
boundary conditions and coordinate resampling. The direct stencil and
intensity stretch APIs have different semantics.

At `ffe7c84`, watershed and local thickness use
[packed validation](CHUNKPROCESSING_RESULTS.md#packed-binary-validation)
for eligible UInt16 inputs. Keep the current morphology routes until a
packed kernel supports qim3d footprints, origins and boundary rules.
The [earlier wheel verification](CHUNKPROCESSING_WHEEL.md#developer-verification-on-26-december-2026)
used ChunkProcessing `9ed4677`. The current adapter requires the matching
public API and native exports. The older compatibility paths described in
the historical results below have been retired.

### Earlier Gaussian policy verification

Verified qim3d `11244d6` plus this change against ChunkProcessing
`cf0ed66` on macOS arm64. For matching Float32/64 Gaussian smoothing
the binding owns the [numerical policy](CHUNKPROCESSING_RESULTS.md#gaussian-propagation).
Both auto and require pass `policy="auto"` and avoid qim3d image scans.
Tests verify a single native scan on ordinary and exceptional images,
zero scans on identity and decisive padding, and separate derivative
eligibility.

| Check | Result |
|---|---|
| Six targeted suites with native checks enabled | 412 passed |
| Guarded subset below | 134 passed in auto and 134 in require |
| Filters without the library | 56 passed and 205 skipped |
| Filters against the previous adapter at `15437cc` | 259 passed with two new auto-policy checks deselected |

The suites overlap. Focused tests set their own modes.

### Initial verification for issues 4–6

Tested qim3d `11244d6` against the release build and
matching Python adapter from ChunkProcessing `ee442cf` on macOS arm64.
The array revision stayed at 2. A positive revision check alone would
enable unsupported requests on earlier installations. See the
[contract](CHUNKPROCESSING.md#whole-array-buffer-extensions)
and [regression cases](../tests/filters/test_chunkprocessing_buffers.py).

| Check | Result |
|---|---|
| Before updating dispatch | 389 prior tests passed. 17 new cases failed and the layout exclusions passed. |
| Public subset and focused checks with direct imports blocked | 129 passed in auto and 129 in require. Focused cases select their own modes. |
| Filters, morphology, operations, segmentation, generation and processing | 407 passed with native tests enabled. Without the adapter and library, 143 passed and 264 skipped. |
| Offline repository suite | 638 passed with native tests enabled. Four local HTTP and two external DOI tests excluded. |
| Older matched pair `a555dd2` | Six automatic fallbacks matched original byte for byte and all six strict calls refused. |

### Reproduce the current guarded subset

Run the guard with the matched adapter and library configured. Exclude
deliberate reference and fallback tests from this command.

```sh
for mode in auto require; do
    QIM3D_BACKEND="$mode" QIM3D_TEST_NATIVE=1 python -B -m pytest -q \
        --no-direct-scipy tests/filters/test_backend_contract.py \
        tests/filters/test_chunkprocessing_buffers.py \
        tests/filters/test_filters.py tests/morphology \
        tests/operations/test_operations.py tests/operations/test_warping.py \
        tests/operations/test_slicing.py tests/segmentation/test_segmentation.py \
        tests/generate tests/processing/test_structure_tensor.py \
        tests/features tests/mesh tests/data_handling tests/test_smoke.py
done
```

## Earlier Python migration verification

Tested qim3d `57b0133` plus this change on macOS arm64 with a matched
ChunkProcessing `a555dd2` release build, Python 3.12.16, NumPy 2.5.5 and
SciPy 1.18.1. See the [Python contract](CHUNKPROCESSING.md#python-side-migration-contract)
and [regression cases](../tests/filters/test_backend_contract.py).

| Check | Result |
|---|---|
| Public subset and focused checks with direct imports blocked | 111 passed in auto and 111 in require. No direct SciPy import from qim3d. |
| Filters, morphology, operations, segmentation, generation and processing | 389 passed with native tests enabled. Without the adapter and library, 143 passed and 246 skipped. |
| Repository suite with native checks enabled | 620 passed. Omitted four local HTTP server and two external DOI tests. |
| Repeat of the 1,194 comparisons below in auto | 1,011 exact matches, three floating matches within tolerance, 130 matching exception types and 50 intentional differences in non-flat morphology. |

All 72 UInt16 non-flat cases matched independent integer vote enumeration
with final clipping in both auto and require. On a UInt32 step from zero to
2³²−1, both native modes return the exact 2D reflected Sobel magnitude
17,179,869,180. Original returned 1 here. **Installing the native library
can change integer results** where the reference path overflows. Missing
libraries in auto and explicit original still use the reference arithmetic.

The suites overlap. The original 101 public tests use the selected mode.
Ten focused cases set their own mode to check strict execution, local
outputs, validation and Dask behavior. The [pytest guard](../tests/conftest.py)
checks direct Python import statements from qim3d, even for cached modules.
It allows reference imports in tests and imports by other packages. It
does not measure native calls. Use the separate ABI tests for that.


## Issue 8 integration

On 21 December 2026, tested qim3d `54d080c` plus the current changes with the release build
and matched adapter from ChunkProcessing `1b2cb73`. On the unchanged
101-test public subset, original passed before integration. Before
changing dispatch, the new library alone reproduced the nine direct
fallbacks and strict failures in the earlier audit below.

| After integration | Passed | Direct SciPy imports requested by qim3d |
|---|---:|---:|
| Automatic selection | 101 | 0 |
| Required native selection | 101 | 0 |

The same import trace covered both runs. The wider filter, morphology,
operation, segmentation, generation and processing suites passed 378
tests with native checks enabled. Without the adapter and library,
138 passed and 240 native checks skipped. All 14 fallback and strict
checks passed with the previous matched release `a6a1ef9` across seven
operations and both integer types. The suites overlap. See the
[operation contract](CHUNKPROCESSING.md#exact-int64-and-uint64-pixels)
and [speedups](CHUNKPROCESSING_RESULTS.md#exact-int64-and-uint64-pixels).

## Earlier audit evidence · 21 December 2026

Audited qim3d `07874bc` on `chunkProcessingBackend` against a release
build of ChunkProcessing `1ac3f94`, array revision 2. Used isolated source
copies on macOS arm64 with Python 3.12.16, NumPy 2.5.5 and SciPy 1.18.1.
Later upstream work is outside this baseline. Linux and Windows remain
unverified. See [build instructions](CHUNKPROCESSING.md#local-reproduction-and-status)
and the [public performance comparisons](CHUNKPROCESSING_RESULTS.md).

| Check | Result |
|---|---|
| Runtime inventory | Parsed all 70 Python files under `qim3d/`. Ten executable SciPy imports in four files. All use ndimage. |
| Repository tests | 575 collected and passed across two runs. 569 with auto and native tests enabled, then four local server and two external DOI tests with network access. |
| Targeted native checks | 337 passed with auto, 239 in the documented strict subset. These overlap the repository suite. Some tests set their own mode. |
| Expanded public regression subset | 101 passed in auto. In require, 90 passed, six slice tests failed and five tests hit the same component fixture error. |
| Additional filter comparisons | 1,194 requests with seed 515. Auto matched the original backend exactly in 1,061, within floating tolerance in three and by exception type in 130. |

In the 101-test subset a temporary wrapper around `builtins.__import__`
recorded requests for `scipy` or `scipy.*` from modules whose
`__name__` started with `qim3d.`, even when SciPy was already loaded.
It found **nine direct fallback calls**. Eight were
linear `map_coordinates` calls on the Int64 ramp from
[test_slicing.py](../tests/operations/test_slicing.py). One was `label`
on the shared Int64 array from
[test_segmentation.py](../tests/segmentation/test_segmentation.py).
The strict failures reproduced both exclusions at this earlier pin.
Issue 8 subsequently resolved both with the original fixtures.

The additional comparisons used `QIM3D_BACKEND=original` as the control
and included YX and ZYX, a singleton axis,
reversed axes, shifted origins, footprints, boundary combinations, mixed
destinations and all six grayscale operations. Checked shape and dtype,
with 2e−5 absolute and relative tolerances for the three floating differences.
In require, 50 non-flat cases differed from SciPy. All 72 UInt16 non-flat
cases passed an independent integer enumeration of the active votes,
boundary mapping and final saturation. Keep that mathematical oracle.

## Direct SciPy inventory

Nine executable imports remain across three modules. The `Pipeline` docstring imports
`binary_opening` as a user callback example. The morphology method string
`"scipy.ndimage"` is a public argument. Neither adds a runtime import.
Two wrappers resolve functions by name, so counting literal calls misses
part of the API.

| Runtime owner | Imports | Reference functions and remaining uses |
|---|---:|---|
| [Filter functions and classes](../qim3d/filters/_common_filter_methods.py) | 2 | `_reference_filter` dispatches Gaussian, maximum, minimum and median. Sobel calls directional filters separately. Classes, pipelines, `remove_background` and `make_hollow` share these routes. |
| [Grayscale morphology](../qim3d/morphology/_common_morphologies.py) | 1 | `_grey` selects erosion, dilation, opening, closing and both top hats. The public input remains 3D. |
| [Spatial adapter](../qim3d/_spatial.py) | 6 | `generate_binary_structure` and `label`, `find_objects`, `distance_transform_edt`, `zoom`, `rotate` and `map_coordinates`. Native connectivity maps directly to neighbors. |

[Packaging](../pyproject.toml) still requires `scipy>=1.15.0`.
Tests and benchmarks import it independently.
Keep a reference test environment for those comparisons.

### Whole-array Python coverage

At the earlier `1ac3f94` pin, of 29 names in the Python wrapper's
`__all__`, qim3d used the
private equivalents of 18 in ordinary eligible calls, including both names
for Gaussian smoothing and the label workspace query. Three more are
experimental (gradient, Hessian and tensor), and `affine_plan` is used by
the legacy shear subset. The remaining seven are the three UInt16 aliases,
two correlation calls, `resize_into` and `float_bounds`. These counts include
aliases and helpers. They measure interface use, not independent algorithms.

| Caller | Available now | Remaining conditions |
|---|---|---|
| `filters.Threshold` | Native strict comparison for supported rank 1–4 arrays, direct canonical bytes in NumPy bool output | Fractional integer-image thresholds and unsupported levels retain NumPy. Statistical threshold estimation is separate. Neither blocks SciPy removal. |
| Gaussian | Typed smoothing, mixed integer to floating smoothing, sampled derivatives through six per selected axis with floating or matching 8–32 bit integer output. Exceptional floating smoothing supported. | Boolean images, cross-precision floats, exceptional derivatives and unsupported parameters. Auto handles eligible all-zero scales in NumPy. |
| Minimum, maximum, median | Real numeric and Boolean footprints, integer to floating output, rectangular extrema with one mode per selected axis | Flat kernels propagate active NaNs. Unsupported dtype pairs and unusual ranks/layouts still reach the reference. Reject invalid sparse mode tuples before writing. |
| Sobel and non-flat morphology | Widened integer arithmetic in both native modes with revision 2. | Integer heights must be integral and in range. Boolean non-flat structures, fractional integer votes and mixed morphology outputs need a policy. |
| Segmentation | YX/ZYX labeling and EDT include Int64/UInt64 pixels. Boxes use Int32/Intp labels. Public connected components still requires 3D. | Unsupported views, empty cases and existing label capacity limits. Peak selection and watershed flooding remain in scikit-image. |
| Generation, mesh, utilities, visualization and OME-Zarr | Six zoom sites and linear rotation of generated blobs. Prefiltered integer and floating splines of orders 2–5 on eligible calls. Auto handles eligible zooms that round to an empty output. | Boolean interpolation above order zero, unsupported ranks and views. The private 3D higher-order rotation fallback avoids a full coefficient volume. The current blob caller requests order one. |
| Slicing and warps | Borrowed Float64 coordinates and positive-stride source views, including Int64/UInt64 pixels at orders 0 and 1. Direct stretch and shear plans remain limited to earlier types. | Reversed axes, nonfinite coordinates, 64-bit integer splines and unsupported layouts. |

## Upstream issues and priorities

The [ChunkProcessing tracker](https://github.com/sporring/ChunkProcessing/issues)
already has these issues. The links follow the maintainer’s updated
`notes/GITHUB_ISSUES.md` in the neighbouring worktree. Priorities reflect
qim3d’s needs. The acceptance cases below are additions to the existing
issues. Issue numbers and historical qim3d request IDs are separate.

| Priority | GitHub issue | Consumer acceptance |
|---|---|---|
| Integrated | [#8 Define exact Int64 and UInt64 pixel support operation by operation](https://github.com/sporring/ChunkProcessing/issues/8) | Passed the public subset in both modes. Keep coverage operation-specific. |
| Integrated | [#4 Matching integer Gaussian derivative destinations](https://github.com/sporring/ChunkProcessing/issues/4) | Signed Float64 partials and one final rounding. See request 2. |
| Integrated | [#5 Exceptional floating-point behavior](https://github.com/sporring/ChunkProcessing/issues/5) | Propagation on flat ranks, flat morphology and smoothing. See request 4. |
| Integrated | [#6 Borrow strided NumPy views](https://github.com/sporring/ChunkProcessing/issues/6) | Positive-stride sampling sources, including RGB channels. |
| Backlog | [#9 Filter views, writable destinations and reversed axes](https://github.com/sporring/ChunkProcessing/issues/9) | See request 6. Historical request 9 concerns Gaussian orders and belongs to GitHub issue 7. |
| P3 | [#7 Establish a safe upper bound for sampled Gaussian derivative orders above six](https://github.com/sporring/ChunkProcessing/issues/7) | No current internal caller requires an order above six. See request 9. |
| Performance | [#2 Isolate Python threshold overhead against NumPy](https://github.com/sporring/ChunkProcessing/issues/2) | Retain strict comparison, destination ownership and the direct NumPy baseline. |

[Evaluate Float64 arithmetic for Int32 and Float32 convolution (#1)](https://github.com/sporring/ChunkProcessing/issues/1)
and [Avoid full histogram validation on every short 16-bit equalization span (#3)](https://github.com/sporring/ChunkProcessing/issues/3)
have no direct ndimage replacement role here.

The original qim3d requests for integer splines (1), widened Sobel (3),
per-axis extrema (5), additional floating destinations (7) and YX objects
(8) are delivered for the agreed subsets. Request 2 has floating and matching integer
destinations and request 9 has order six. Use the public backend's
generic bound methods without a leading library argument. Leave scalar
specialization in ChunkProcessing. Preserve .NET’s canonical UInt8 masks,
NumPy Boolean destinations and StackProcessing’s storage conventions.

### Int64 and UInt64 coverage delivered for issue #8

1. **Nonzero classification.** Use `label_into(src, connectivity,
   labels, parents)` for aligned, read-only Int64 and UInt64 YX/ZYX sources.
   Keep compact first-occurrence IDs, existing Int32/Intp output selection,
   parent workspace and 4/8 or 6/18/26 connectivity. Read nonzero directly.
   The same predicate can serve `edt_into(mask, distances, work=None)`.
   Test zero, −1, both endpoints, values above 2⁵³, disconnected islands
   and late bridges. No converted mask or source image.
2. **Point sampling.** Use `sample_into(src, coords, order, mode, cval,
   out, *, prefilter=False, work=None)` for matching integer destinations.
   Use orders 0 and 1 with constant zero or nearest exterior.
   Preserve input bits at exact knots and at order-zero selections.
   Linear interpolation rounds once with half ties away from zero.
   Test adjacent values above 2⁵³, opposite extremes, the 10³ ramp with seeded slices,
   negative coordinates and a 5×8 oblique slice. Use a high-precision
   reference. Never cast the full source or pass large IDs through Float64.
3. Centered reflected size-three extrema, eligible odd medians and
   integer thresholds preserve exact ordering of adjacent 64-bit samples.
   General rank plans, mixed output, Gaussian, Sobel and morphology still
   need the reference path for these types.

## Work owned by qim3d

### Before changing a dependency or default

1. **Define the fallback contract.** With no configured library, auto
   still needs the reference implementation. Keep `original` available for
   comparison. Decide whether to guarantee a matched installation or ship
   a documented optional reference extra with actionable errors for gaps.
   Preserve current user behavior until that decision is made. Test a
   fresh installed wheel on Linux, Windows and macOS with and without
   the native asset. The [local 0.1.0 trial](CHUNKPROCESSING_WHEEL.md)
   passed on macOS arm64 without a source checkout or path override.
   Validate the remaining platform artifacts against numerical API revision 11.
2. **Complete validation for the supported surface.** Eligible filters
   now normalize integer arguments, real masks and filter grid aliases.
   qim3d handles the size/footprint warning and common errors for axes,
   lengths, origins, radii, unknown keywords and invalid destinations.
   Some invalid requests still reach the reference, including out-of-range
   axes and unsupported boundary combinations. With a 3D array and
   `axes=4`, SciPy 1.18.1 raises AxisError for maximum, IndexError for
   median and ValueError for grey dilation. A tuple can change the error.
   Check supported versions before replacing these fallback paths.
3. **Decide the supported surface.** Valid reference calls still include
   rank-one filters, higher ranks, Boolean smoothing and interpolation,
   Float32 → Float64 Gaussian, integer narrowing, complex data on some
   operations, aliases and caller-owned overlapping arrays. Record which
   require an optional reference path. Keep invalid requests distinct
   from missing functionality. Avoid assuming that a 2D/3D scalar kernel
   understands batch, component or time axes.

### Python behavior after this pass

* [Dask Sobel](../qim3d/filters/_common_filter_methods.py) handles NumPy and Dask
  inputs. It combines overlapping directional filters before one eager
  computation. Dask retains reference arithmetic. The class honors chunks.
* [Random slicing](../qim3d/operations/_slicing_operations.py) accepts ZYX
  and ZYXC. All channels use the same spatial plane. Verified interleaved
  channel views use their original pointers. Each call writes one dense
  plane in the final allocation. Moving the channel axis is a view.
* [Curve and twist](../qim3d/operations/_volume_operations.py) use position
  zero for a singleton axis, retaining explicit curve offsets.
* In auto, eligible zero-scale Gaussian calls write directly to the
  requested destination or return a typed copy. Eligible zooms rounding
  to zero return an empty array. Neither requires probing the library.
  Overlapping outputs stay on the reference path.
* Separately, the unexported `normalize` casts an entire array to Python
  `int` and raises TypeError on a volume. Define its intended output or
  retire it independently. It has no direct SciPy dependency.

### Memory and execution review

* `_dense` deliberately excludes subclasses, memmaps, negative strides,
  non-native byte order and non-C layouts. Sampling separately accepts
  verified positive strides with an owning NumPy allocation. TIFF virtual stacks can be
  memmaps and `operations.subsample` returns a view. Distinguish a dense
  mapping with a live owner from an arbitrary array subclass and from
  strided storage. Preserve borrowed lifetimes through GIL-releasing calls.
* `curve_warp`, `center_twist`, higher-order shear and the stretch endpoint
  fallback can allocate three Float64 coordinate fields, **24 bytes per
  output voxel**, before interpolation. At 256×512×512 this is 1.5 GiB
  before the image and spline coefficients. For large workloads evaluate
  compact transform descriptors with the same coordinate order and tie
  rules. Existing native sampling already covers the arithmetic.
* `boxes(labels, index)` allocates starts, stops and flags through the
  requested ID. A 3D query costs 49 bytes per ID on a 64-bit host before
  Python conversion. Consider a single-ID bounds operation only after
  measuring sparse high IDs. Labels are mutable, so cached bounds can age.
* Flat rank filters avoid scanning values. Current floating smoothing
  uses at most one native scan. Earlier bindings and derivatives still
  use qim3d checks. Sampling also scans coordinates.
  `_safe_heights` checks source extrema on
  older typed integer paths. Revision 2 widens directly. Account for these passes in public benchmarks.
* Structure tensor is opt-in. The default noise path uses a seeded Float64
  volume and integer inputs first convert to Float32. Keep component order
  private and compare eigenvectors up to sign and degenerate subspaces.
  Gradient and Hessian helpers have test callers. Neither requires a
  change to the shared storage convention.
* [OME-Zarr](../qim3d/io/_ome_zarr.py) applies grid-constant zoom to each
  Dask block with a final crop and rechunk. Keep block-local coordinates,
  lazy scheduling and the empty metadata path. Its local exteriors are
  distinct from global physical boundaries for neighborhood filtering.
  No assembled halos or per-plane Python loops are needed here.

### Separate opportunities after direct SciPy work

The seven `operations.threshold` estimators use scikit-image. The strict
mask filter only consumes an already chosen level. `filters.tophat`
estimates background using a ball and differs from a public grayscale
top hat. `detection` calls `blob_dog` with scale selection, overlap pruning
and radius-to-mask conversion. Watershed peak selection and flooding,
local thickness, profiles, color conversion and mesh generation have
separate contracts. The existing [broader requests](CHUNKPROCESSING_REQUIREMENTS.md)
cover these. Prioritize measured costs such as `features.prepare_obj`
copying the image before thresholding, repeated `unique` scans, and
`fade_mask` building full coordinate grids. Keep plotting, I/O, metadata,
application pipelines and model training with their existing owners.

## Exit criteria for removing the direct requirement

- Exercise each supported public family with direct SciPy imports from
  qim3d blocked. Allow independent SciPy imports in third-party code and
  comparison tests. Include the Int64 fixtures, Dask and no-library cases.
- Log eligibility and verify actual native entry on benchmark paths.
  Require one operation call, exact destination identity and unchanged
  inputs. Allow fallback only before computation. Propagate native errors
  after execution starts, including partial writes.
- Keep a tested outcome for every intentional fallback. Compare masks,
  labels, ranks and conversions exactly against the adopted contracts.
  Use justified tolerances for floating work and explicit overflow fixtures.
- Confirm installed-package coverage and memory budgets before editing
  `pyproject.toml`. Speedups alone do not establish compatibility.

## Shared contract for the open native requests

- Unless narrowed below, use nonempty YX and ZYX, native-endian, aligned
  C-order arrays. Integer types here mean signed and unsigned 8, 16 and
  32 bits. Floating types mean Float32 and Float64. Accept read-only inputs.
  Return the exact writable destination except where a count is specified.
- Borrow synchronously, retain owners during execution and release the GIL
  for native work. Reject invalid parameters, overlapping writable regions,
  short scratch and shape or byte-count overflow before mutation. Keep one
  native call per operation. Avoid implicit casts, full-image staging,
  assembled halos, Python loops over planes and nested worker pools.
- Expose the required scratch dtype and byte bound before allocation.
  Reuse existing plan queries where possible. Keep the dense fast path.
  Preserve `open_backend(path)` and document supported calls for each
  Python API revision so qim3d can decline unsupported requests before execution.
- Follow ChunkProcessing `spec/numerics.md`. Specify the mathematical
  operation, support, coordinate mapping, arithmetic order, storage precision,
  conversion points and exceptional inputs **before implementation**.
  Proposed rounding rules below apply only to new paths. Keep current
  consumer profiles until adoption is explicit.

## 2. Integer-source Gaussian derivatives

**Closed and integrated in issue #4.** Use
`gaussian_derivative_into(src, sigma, out, *, order, axes=None,
radius=None, mode="reflect", cval=0, scratch=None)` with matching signed
or unsigned 8/16/32-bit output. Keep signed Float64 partials in axis order,
round once to nearest even and saturate. Negative derivatives on unsigned
images can become zero. Request floating output to retain them. This can
change results compared with SciPy's intermediate integer stores.

The binding queries `gaussian_derivative_workspace_bytes` before allocating.
At 64×96×128, σ = 1 and order (1,0,0), the rolling cache, line and taps
use 443,352 bytes against 6,291,456 for a Float64 volume. Wide supports
use tiling. Tests compare the query with the workspace handed to Rust,
check exact half ties and verify original input and destination addresses.

## 4. Exceptional floating-point inputs

**Closed and integrated in issue #5.** Use `policy="propagate"` for
Float32/64 flat rank and morphology calls. Active NaNs propagate regardless
of sign. Excluded votes do not count. Negative zero precedes positive zero.
For matching floating smoothing use `policy="auto"`. The binding chooses
propagation for exceptional inputs, negative zero and possible pair overflow. Skip zero-weight taps. Opposing infinities
produce NaN and a single infinity sign dominates. Check classification and
zero signs independently of finite tolerances. Derivatives, non-flat
structures, Sobel and sampling retain separate eligibility limits.

## 6. Borrowed strided inputs and destinations

**Closed and integrated in issue #6.** Borrow aligned positive-stride
YX or ZYX sampling sources via `sample_into` and sampling plans. Validate
the reachable byte range against contiguous NumPy-owned backing storage
before scanning values. Preserve each dense dtype and order restriction.
Test stepped crops, transposes, Fortran layouts, read-only channels,
spline coefficients and exact 64-bit point sampling. Coordinates,
workspace and output remain dense.

**Backlog · [GitHub #9](https://github.com/sporring/ChunkProcessing/issues/9).**
Keep existing whole-array `*_into` and plan `apply_into` signatures, dense
fast paths and the .NET ABI. Extend rank filters and Gaussian calls to
positive-stride input channels and stepped crops. Support writable views
that are disjoint at the element level, including separate channels in the
same allocation. Reject actual overlap and internally aliased writes
before mutation. Evaluate reversed axes using checked signed offsets and
bounds against a known live owner. Keep logical axes, borders, rounding
and dtypes independent of physical layout. No implicit copies or repacking.

Verify actual pointers, channel sentinels, untouched output gaps, negative
and broadcast strides, overlap rejection, and agreement with dense results.
Measure single-worker throughput, allocations and peak workspace for
dense and strided inputs and outputs separately. Until then, these
layouts use automatic fallback or strict refusal.

## 9. Gaussian derivative orders above six

**Issue #7.** Retain explicit rejection above the verified bound.

Keep the delivered Float32 and Float64 order six support in
`gaussian_derivative_into`. Specify a verified upper bound for subsequent
orders and reject unsupported or unrepresentable taps before writing.
Keep the existing pass order, radii, boundaries and one-line scratch.
This does not request higher finite-difference stencils.

**Acceptance.** Use high-precision analytic derivatives of the Gaussian
weighted by the normalized discrete smoothing kernel. Check even and odd
parity, the sign on an impulse, mixed orders, small scales, explicit radii,
and the first unsupported order. Set order- and scale-aware tolerances
before extending the supported range.

## Evidence to return with each delivery

1. Add independent fixtures first. Run deterministic tests without SciPy
   on Windows, Linux and macOS where available. State which targets were
   actually tested. Include short scratch, guards, aliasing, mutable
   inputs between calls, vector tails and equivalent execution paths.
2. Check exact integer conversions and specified bit patterns. For normalized
   floating spline and derivative fixtures start with absolute and relative
   tolerances of 2e−5 for Float32 and 1e−10 for Float64. Justify adjustments
   beforehand. Use SciPy for comparison and record minimal reproducers,
   versions, independent expectations and explanations for discrepancies.
3. Return the tested revision, API examples, eligibility rules, workspace
   formulas, known exclusions and release measurements. Include warm-ups,
   median, thread count, allocations and copied bytes for fresh and reused
   destinations. Include odd, singleton and 64×96×128 cases. qim3d will
   validate public calls and report speedup against original qim3d `6bebbc4`.
