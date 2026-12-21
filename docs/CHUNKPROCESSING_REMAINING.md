# What remains in the ChunkProcessing migration?

**Keep the direct SciPy dependency for now.** All 18 original ndimage
functions have a replacement for at least one input class. Int64 labeling
and linear slice sampling now run natively. The next step is to define
which inputs qim3d promises to handle without SciPy, including unsupported
layouts, exceptional floating-point inputs and integer Gaussian derivatives.

This is the active handover for the [broader inventory](CHUNKPROCESSING_REQUIREMENTS.md).
It covers image processing performed directly by qim3d. Dependencies of
other packages, user-supplied pipeline callbacks and new public APIs are
outside the removal decision. Keep whole-array calls and the current
Dask scheduling model. No streaming interface is requested.

## Python migration verification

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

Run the guard with the matched adapter and library configured. Exclude
deliberate reference and fallback tests from this command.

```sh
for mode in auto require; do
    QIM3D_BACKEND="$mode" QIM3D_TEST_NATIVE=1 python -B -m pytest -q \
        --no-direct-scipy tests/filters/test_backend_contract.py \
        tests/filters/test_filters.py tests/morphology \
        tests/operations/test_operations.py tests/operations/test_warping.py \
        tests/operations/test_slicing.py tests/segmentation/test_segmentation.py \
        tests/generate tests/processing/test_structure_tensor.py \
        tests/features tests/mesh tests/data_handling tests/test_smoke.py
done
```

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
| Gaussian | Typed smoothing, mixed integer to floating smoothing, sampled derivatives through six per selected axis with floating output | A positive order on an integer image defaults to integer output. Also review Boolean images, cross-precision floats, nonfinite values and unsupported parameters. Auto handles eligible all-zero scales in NumPy. |
| Minimum, maximum, median | Real numeric and Boolean footprints, integer to floating output, rectangular extrema with one mode per selected axis | Unsupported dtype pairs, exceptional floats and unusual ranks/layouts still reach the reference. Reject invalid sparse mode tuples before writing. |
| Sobel and non-flat morphology | Widened integer arithmetic in both native modes with revision 2. | Integer heights must be integral and in range. Boolean non-flat structures, fractional integer votes and mixed morphology outputs need a policy. |
| Segmentation | YX/ZYX labeling and EDT include Int64/UInt64 pixels. Boxes use Int32/Intp labels. Public connected components still requires 3D. | Unsupported views, empty cases and existing label capacity limits. Peak selection and watershed flooding remain in scikit-image. |
| Generation, mesh, utilities, visualization and OME-Zarr | Six zoom sites and linear rotation of generated blobs. Prefiltered integer and floating splines of orders 2–5 on eligible calls. Auto handles eligible zooms that round to an empty output. | Boolean interpolation above order zero, unsupported ranks and views. The private 3D higher-order rotation fallback avoids a full coefficient volume. The current blob caller requests order one. |
| Slicing and warps | Borrowed Float64 coordinates, including Int64/UInt64 pixels at orders 0 and 1. Direct stretch and shear plans remain limited to earlier types. | Strided channels, nonfinite coordinates, 64-bit integer splines and unsupported layouts. |

## Upstream issues and priorities

The [ChunkProcessing tracker](https://github.com/sporring/ChunkProcessing/issues)
already has these issues. The links follow the maintainer’s updated
`notes/GITHUB_ISSUES.md` in the neighbouring worktree. Priorities reflect
qim3d’s needs. The acceptance cases below are additions to the existing
issues. Issue numbers and historical qim3d request IDs are separate.

| Priority | GitHub issue | Consumer acceptance |
|---|---|---|
| Integrated | [#8 Define exact Int64 and UInt64 pixel support operation by operation](https://github.com/sporring/ChunkProcessing/issues/8) | Passed the public subset in both modes. Keep coverage operation-specific. |
| P1 | [#4 Support matching integer Gaussian derivative destinations with bounded scratch](https://github.com/sporring/ChunkProcessing/issues/4) | Preserve negative partials through smoothing. See request 2. |
| P1 | [#5 Specify exceptional floating-point behavior across equivalent filter paths](https://github.com/sporring/ChunkProcessing/issues/5) | Check classification and zero sign across fast and general paths. See request 4. |
| P2 | [#6 Borrow strided NumPy views without channel repacking](https://github.com/sporring/ChunkProcessing/issues/6) | Start with scalar channel reads and stepped crops. See request 6. |
| P3 | [#7 Establish a safe upper bound for sampled Gaussian derivative orders above six](https://github.com/sporring/ChunkProcessing/issues/7) | No current internal caller requires an order above six. See request 9. |
| Performance | [#2 Isolate Python threshold overhead against NumPy](https://github.com/sporring/ChunkProcessing/issues/2) | Retain strict comparison, destination ownership and the direct NumPy baseline. |

[Evaluate Float64 arithmetic for Int32 and Float32 convolution (#1)](https://github.com/sporring/ChunkProcessing/issues/1)
and [Avoid full histogram validation on every short 16-bit equalization span (#3)](https://github.com/sporring/ChunkProcessing/issues/3)
have no direct ndimage replacement role here.

The original qim3d requests for integer splines (1), widened Sobel (3),
per-axis extrema (5), additional floating destinations (7) and YX objects
(8) are delivered for the agreed subsets. Request 2 has floating
destinations and request 9 has order six. Keep the existing generic
Python calls with a leading `lib` in the private adapter. Leave scalar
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
   the native asset. A source checkout and an environment variable
   currently supply the private adapter and library.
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
  and ZYXC. All channels use the same spatial plane. Interleaved channel
  views still use the reference sampler pending issue 6.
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
  non-native byte order and non-C layouts. TIFF virtual stacks can be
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
* `_compatible_values` can read a floating image three times. Sampling also
  scans coordinates. Keep the current reductions until a combined scan
  wins on the relevant targets. `_safe_heights` checks source extrema on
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
  Preserve `load_matched(path)` and identify each new capability in the
  matched binding so qim3d can decline unsupported requests before execution.
- Follow ChunkProcessing `spec/numerics.md`. Specify the mathematical
  operation, support, coordinate mapping, arithmetic order, storage precision,
  conversion points and exceptional inputs **before implementation**.
  Proposed rounding rules below apply only to new paths. Keep current
  consumer profiles until adoption is explicit.

## 2. Integer-source Gaussian derivatives

**Open part of issue #4.** The default integer destination still needs support.

Extend `gaussian_derivative_into(src, sigma, out, *, order, axes=None,
radius=None, mode="reflect", cval=0, scratch=None)` to matching integer
destinations. All six integer sources to Float32/64 are delivered.
Preserve sampled derivatives, selected pass order,
orders 0–6, at least one derivative, per-axis scales, zero-scale skips,
explicit radii and the five existing boundary modes.

Use Float64 tap accumulation. For floating output use its precision between
passes and reuse the output plus one typed line. For integer output keep
signed floating intermediates and round once at the end, proposed nearest
even with saturation. Avoid a full floating conversion image. Keep the current typed
smoothing contract separate.

### Workspace decision for matching integer output

Proceed with the proposed rolling algorithm subject to a preflight
workspace query. Keep `gaussian_derivative_into` and add a query such as
`gaussian_derivative_workspace_bytes(shape, dtype, sigma, *, order,
axes=None, radius=None, mode="reflect")` for matching integer output.
Report a checked upper bound including taps, line, index metadata and
alignment. Specify the scratch dtype. Reject insufficient scratch before
writing. Keep the existing floating path unchanged.

* For three active passes A,B,C in requested order, cache at most
  `8 × nA × nB × min(nC, 2rC + 1)` bytes of Float64 AB results plus
  a longest line, taps and plane keys. Recompute dropped planes at
  wraps. Borrow input and map exterior coordinates directly.
* For 64×96×128 in Z,Y,X order with σ = 1 and radius 4, the plane
  cache is 432 KiB plus a 1 KiB line and metadata. One full Float64
  volume would cost 6 MiB. If the last support spans the final axis,
  the cache can reach that full volume. Tile an earlier axis with
  recomputation or expose this case before allocation so qim3d can
  decline it. Never silently allocate a full floating image.
* Two active axes can process independent slices. Prefer a rolling
  line cache or recomputation for YX to avoid a whole Float64 image.
  One active axis needs no floating image. Skip zero scales first.
  Round once to nearest even and saturate to the destination range.
* Exercise reordered axes, all five modes, singleton and short last
  axes, oversized supports, multiple wraps and a scratch buffer one
  element short. Check the reported bound and actual peak on each case.

**Acceptance.** Compare against high-precision direct sums of sampled
derivative taps. Use opposing ramps, impulses, mixed partials, radius zero,
reordered axes and a falling edge followed by smoothing. Check sign and
scale before conversion. A negative derivative must never become a large
positive contribution to a later pass.

## 4. Exceptional floating-point inputs

**Issue #5.** The rules below are proposed acceptance criteria.

Publish an explicit contract for Float32/64 `grey_plan` extrema,
`median_plan`, the corresponding fast paths and `gaussian_into`. Provide
an opt-in policy where existing semantics differ. Retain existing total
ordering for consumers that select it. Document the supported exceptional
cases for derivatives, Sobel and sampling separately.

- Under the proposed rank rule an active NaN propagates regardless of sign or
  payload. Ignore excluded footprint entries. Order infinities numerically,
  with −0 preceding +0 for minimum, maximum and upper median.
- For positive smoothing weights, propagate a contributing NaN. A sole
  infinity sign dominates finite samples. Opposing infinities yield NaN.
  Exclude zero-weight taps. Specify how to avoid intermediate overflow
  when a finite result is representable, or state the unsupported range.
- Preserve existing workspace bounds. Do not allocate an image-sized
  validity mask. Where a whole-image scan remains necessary, report
  its cost separately. The existing `float_bounds` API is sufficient.

**Acceptance.** Test both NaN signs, ±infinity, signed-zero ties, constant
exteriors and a near-maximum finite constant. Compare equivalent dense,
separable, sparse and vector-tail paths. Reflected width-three maximum
on `[1, NaN, 2]` should give three NaNs under the proposed rule. Check
classification and sign bits independently of ordinary error tolerances.

## 6. Borrowed strided inputs and destinations

**Issue #6.** The first consumer is channel-last slice sampling.

Extend existing `sample_into`, sampling plan `apply_into` and filter
`*_into` or `apply_into` calls without changing their public signatures.
Start with positive-stride source views for sampling, especially a scalar
channel of an interleaved YX or ZYX image. Next cover stepped crops,
transposed and Fortran views, then disjoint writable output views and
negative strides where safe. Use the same dtype pairs as each dense call.

Validate signed byte offsets, reachable backing storage, alignment,
owner lifetime and absence of writable aliasing. Reject unsafe layouts
before writes. Keep the logical axis order and physical border semantics.
No automatic contiguous copies. A Python-side descriptor may adapt these
views without changing the shared dense storage convention.

**Acceptance.** Check actual pointers and allocated bytes. Compare views
to independent logical-index fixtures. Test channel sentinels, a reversed
axis, padded rows, read-only views, untouched output gaps, deliberately
overlapping destinations and dense-path throughput.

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
3. Return the tested revision, API examples, capability checks, workspace
   formulas, known exclusions and release measurements. Include warm-ups,
   median, thread count, allocations and copied bytes for fresh and reused
   destinations. Include odd, singleton and 64×96×128 cases. qim3d will
   validate public calls and report speedup against original qim3d `6bebbc4`.
