# Python bindings and kernels requested from ChunkProcessing

**For the ChunkProcessing development thread · 30 December 2026**

The [v0.2.0 development build](CHUNKPROCESSING_WHEEL.md#v020-development-verification)
needs no additional numerical bindings. The versioning request was delivered
at `2a69c82` in Python package `0.2.0.dev1`. qim3d accepts numerical API
revision 11 or later. Keep native compatibility validation in `open_backend()`
and preserve its failure diagnostics. Keep strict thresholding into NumPy
bool alongside the explicit packed producers.

### Planar follow-up · API revision 11

The [consumer checks](CHUNKPROCESSING_WHEEL.md#v020-development-verification)
found no blocking interface gaps. All reflected filter examples below
show the boundary qim3d explicitly requests. Revision 11 defaults configurable
filters to zero exterior. Keep reflected unnormalized Sobel and the sampled
3D tensor plan separate from normalized Sobel and direct planar tensor fields.

**P2 · Profile planar labeling on an idle host.** Compare `label_into`
with reused UInt32 parents and the allocating qim3d call for 8², 32²,
128² and non-square masks. Include all zero, all foreground and
independent random foreground at 50%. Check both connectivities,
row-major first occurrence and exact counts. Preserve caller ownership,
the parent bound and zero-copy inputs. Our loaded-host results suggest
checking the 128² uniform and random cases before adding any special case.

The [packed binary check](CHUNKPROCESSING_RESULTS.md#packed-binary-validation)
uses existing operations. A future low-priority `has_at_most_two_values(src) -> bool`
could eliminate the remaining mask and memory passes. Start with borrowed,
read-only, dense UInt16 YX and ZYX inputs. Accept any two values, including
nonzero pairs, and stop on the third distinct value. Require constant
workspace, no retained pointers and exact agreement with `np.unique` on
constants, extrema, alternating pairs and a third value at the last pixel.

Use the [active Section 1 handover](CHUNKPROCESSING_REMAINING.md) for
the current status. The initial inventory tested
qim3d `d2d9cc0` plus this integration against ChunkProcessing `0fffbca`.
See [results](CHUNKPROCESSING_RESULTS.md). This document retains the
broader inventory, earlier observations and longer-term proposals.

ChunkProcessing `ee442cf` closes #4–6. Matching integer derivatives,
exceptional floating-point policies and positive-stride sampling are
integrated. [Issue #9](https://github.com/sporring/ChunkProcessing/issues/9)
covers the remaining views. The [optimized Gaussian propagation path](CHUNKPROCESSING_RESULTS.md#gaussian-propagation)
is verified at `15437cc`. With `cf0ed66`, qim3d delegates matching
Float32/64 smoothing to `gaussian_into(..., policy="auto")`. Derivatives
remain separate. Public API revision 1 includes this policy.

Issue #8 is integrated at ChunkProcessing `1b2cb73`. See the
[64-bit pixel contract](CHUNKPROCESSING.md#exact-int64-and-uint64-pixels)
for the exact selection, classification and point-sampling calls.
The 101-test public regression subset now passes in both modes.
No new sparse histogram or comparison binding is needed for qim3d.

Keep StackProcessing's storage, scheduling, numerical conventions and
existing .NET calls intact. Implement the native work in ChunkProcessing.
qim3d will own dispatch, validation, defaults, classes, metadata, saved
outputs, warnings, Dask and fallback. No new public qim3d arguments.

**Delivered and integrated** — General min, max and median, including
even supports and shifted footprints, all six flat grayscale operations,
separable dense rectangles, Gaussian smoothing in five modes and reflected
floating and integer Sobel. Sampled and centered gradients, Hessians and
tensor plans are available for [explicit experiments](CHUNKPROCESSING.md#gaussian-derivatives-and-structure-tensors)
in qim3d. The spatial release adds selected filter axes, ordered and
mixed Gaussian smoothing, one Gaussian partial, labeling, boxes, exact
EDT, nearest and linear sampling, affine and rotation plans. All have
qim3d adapters. The matched extension also delivers corrected exterior
weights, direct shear, floating splines, higher and mixed floating
Gaussian derivatives, non-flat morphology, a bounds scan and complete
library matching. The automatic smoothing policy now owns its bounds check.
Standalone dtype conversion belongs to qim3d.
The goal is to replace image-processing calls made directly by qim3d.
Other packages can continue to use SciPy.

## Numerical priorities for the next release

Prefer accuracy against the mathematical operation and consistent results
across platforms, data layouts and equivalent execution paths. Preserve
the requested support, origin, boundary conditions, axis order, output
dtype and destination identity. Use SciPy as a comparison implementation.
When its result depends on traversal order, intermediate overflow or the
installed build, decide against an independent reference and record the
difference. No new SciPy emulation mode is requested for those cases.

The following numerical choices are proposals for the new paths. Keep
existing StackProcessing contracts and qim3d dispatch unchanged until
the new rules have fixtures and an explicit adoption decision. In
particular, changing which library is installed should not silently
change the treatment of missing data or overflow.

## What blocks removing direct SciPy use

The `53c4ba2` AST scan of runtime Python under `qim3d/` found 32 call sites in
12 modules, all using `scipy.ndimage`. These counts describe source
coverage at that revision. The current filters share a lazy fallback
helper, so counting literal call expressions misses those calls. All 18 distinct functions
now have an eligible path, counting direct connectivity mapping in qim3d.
Threshold replaces a NumPy comparison.

| Area | Functions / calls | Outstanding work for full-volume Python calls |
|---|---:|---|
| Gaussian, maximum, minimum, median | 4 / 4 | Orders above six, exceptional derivative inputs, filter views and unsupported dtype pairs. |
| Sobel | 1 / 3 | Widened integer arithmetic in auto and require with revision 2. Dask keeps reference arithmetic. |
| Grayscale morphology | 6 / 6 | Widened integer arithmetic in auto and require with revision 2. Non-flat Boolean inputs still use the reference path. |
| Geometry | 3 / 13 | Integer and floating splines integrated. Positive-stride channel reads integrated. Reversed axes and higher-order 3D rotations still use SciPy. |
| Components | 3 / 5 | YX and ZYX labels and boxes integrated. Consider less parent storage for sparse masks and a single-ID bounds query. |
| Distance | 1 / 1 | Exact YX and ZYX Float64 unit spacing integrated. Other layouts need fallback. |

For this narrower goal, prioritize these rows over Otsu estimation, tensor
analysis or watershed flooding. Those operations use other libraries.
Keep the existing `method="scipy.ndimage"` morphology argument compatible.
Eligible calls prefer ChunkProcessing when configured. A subprocess with
SciPy blocked executes native filters, morphology, labels, boxes, EDT and zoom. Unsupported calls still use SciPy in auto. Keep testing other modules
independently, allowing third-party packages to use SciPy.

## Floating-point eligibility and 2D storage

Revision 11 accepts YX arrays directly. Preserve the rank of both YX and
1×Y×X inputs, including zero stride on singleton axes and one XY scratch
plane for two active Gaussian passes. For constant median, count votes on
real singleton axes through the general plan.

**Delivered · Floating bounds.** `float_bounds(src)` returns finite
min/max plus nonfinite and negative-zero flags in one pass. The flags
correctly detected a negative zero in the seeded Float32 test. The
existing eligibility reductions were faster on both precisions on the M1.
The automatic smoothing binding now uses this scan internally.
Do not pre-scan those images in qim3d or reuse results across mutable calls.

## Boundary options requested for qim3d

Keep the efficient standalone defaults. Expose compatible alternatives
on whole-array Python calls, with the same borrowed storage and scratch
bounds. qim3d will select them explicitly, even when they take longer.
Apply the chosen rule at physical edges without assembling a padded
image. Until an option is available, unsupported calls stay on SciPy.

* **Delivered.** Keep `median_into(..., boundary="reflect")`. qim3d selects
  it for the default and explicit reflection. The standalone `"zero"`
  option matches explicit constant zero on volumes without singleton
  axes. Size-three extrema already match reflection by clipping.
  `gaussian_zyx_into` already provides the required reflected Gaussian.
* **Delivered.** `median_plan` and `grey_plan` handle all five modes,
  including constant votes on singleton axes. The new whole-array Sobel
  gives reflected, unnormalized magnitude for integer and floating inputs.
* **Delivered.** `gaussian_into(src, sigma, out, *, radius=None,
  scratch=None, boundary="reflect", cval=0)` supports reflect, nearest,
  constant, mirror and periodic (SciPy wrap) with typed ZYX passes. Keep those guarantees
  for the delivered derivatives and per-axis mode sequences.
* **Delivered · Geometry.** Preserve the zoom, sampling and affine modes below,
  especially constant exterior for slices and rotations, nearest for
  volume warps, and grid-constant with grid mode for OME-Zarr. Keep
  endpoint clamping as a separate choice.
* **Acceptance.** Compare full asymmetric ramps, edge impulses, nonzero
  constants and singletons with the requested SciPy mode. Include
  supports wider than the image and nonzero `cval`. Check repeated votes,
  edge selection and output identity. Report time and scratch for each
  mode separately. Rounding tolerances cannot justify a different border.

## Delivery order

| Priority | Deliverable | Main gap |
|---|---|---|
| P0 | Matching wheel and scalar contracts | Ship paired builds with the delivered load-time check. Verify fused Gaussian fixtures and retain typed scalar comparisons. |
| P1 | Gaussian → Otsu → strict mask → labels and boxes | Otsu estimator semantics remain. Labels and boxes delivered. |
| P2 | Borrowed filter views, writable destinations and reversed axes (#9) | See the [view requirements](CHUNKPROCESSING_REMAINING.md#6-borrowed-strided-inputs-and-destinations). |
| P3 | Gaussian derivative orders above six | Establish independent accuracy budgets. |
| P2 | Interpolation, transforms, remaining estimators and tensor optimization | Match coordinates, precision, pass order and public output layout. |
| P2 | Peak selection, watershed and local thickness | Implement global algorithms with explicit memory bounds and passes. |
| P3 | Blob detection, profiles, color, wider dtype and argument coverage | Close remaining image-library calls and test complete workflows. |

Stages are independently deliverable. A matching local probe is useful
before wheels are ready. Each signature below is a **requested private
Python interface** unless identified as existing. A compiled Python wrapper
may call safe Rust directly. No requirement to expose every operation via
C, or to ship SciPy as a dependency of ChunkProcessing.

## P0 · Binding and memory contract

The [0.1.0 consumer trial](CHUNKPROCESSING_ACCEPTANCE.md) verifies the
Actions core wheel at `a2dbb1c6` on macOS arm64. Keep native code and adapters
paired, with fixed operation contracts for each release. Test CPython
3.12–3.14 on Linux, Windows and macOS without a compiler. Keep ABI checks
and test symbol availability for each wrapper/library pair. Private ABI v1
alone does not guarantee newer functions. Preserve notices, matching source
archives and the upstream release review. Leave qim3d's MIT license intact.

### Public Python requests after the wheel trial

**Delivered at ChunkProcessing `497b155` and integrated in API revision 1.** See the
[installed wheel checks](CHUNKPROCESSING_WHEEL.md). The following are
acceptance criteria for future builds.

1. `chunkprocessing.open_backend(path=None)` returns a cached, independently
   validated backend with bound numerical methods and plans. Preserve
   explicit path, environment override and bundled library precedence.
   Invalid overrides, missing assets and incompatible exports must raise
   `BackendUnavailableError` at selection. A failed operation must never
   be retried. Keep the module default independent of later selections.
2. Keep the cumulative revision 2 contracts for dtype pairs, exact
   integer operations, Gaussian policy, propagation, widened arithmetic,
   FFT and tensor plans. No runtime capability query is requested. Document
   incompatible changes under a separate compatibility boundary and provide the
   eligibility and ownership rules before qim3d opts in.
3. `backend.validate_sampling_source(src)` returns the identical array or
   raises ValueError before any pixel reads. Preserve owner and byte-range
   validation for dense and positive-stride sampling without repacking.
4. Continue allowing ABI instrumentation in development builds for pointer,
   workspace and call-count checks. Production numerical calls require no
   private methods. The [public 0.1.0 trial](CHUNKPROCESSING_ACCEPTANCE.md)
   covered the numerical backend and all three optional formats.
   Repeat the consumer checks on the remaining platforms.

### Existing buffer requirements

* Start with plain native-endian, aligned, C-order NumPy arrays. Spatial
  order is ZYX, X fastest, with explicit axes on other ranks. Inputs may
  be read-only. Validate shape, offsets, active byte ranges, alignment,
  strides, checked products, coverage, writeability and aliasing before
  forming borrows. Disallow writable overlap with any other active range,
  including scratch and descriptors. Allow repeated immutable inputs.
* Unless specified otherwise, `*_into` returns the exact supplied output
  with input shape and dtype. The caller allocates the result once. Borrow
  synchronously, keep owners alive, release on all exits, retain no array
  pointers. No implicit casts, copies, packing, transposes, assembled halos,
  full-sized scratch or per-plane Python loops. Keep zero pixel scratch
  unless a bound is stated below. Reject short scratch before any write.
* The ctypes adapter now releases the GIL via `CDLL`. Preserve this for
  long calls in any future compiled adapter after securing owners. The host
  guarantees no concurrent mutation or resizing. No Python callbacks or
  nested pools. Verify interleaved calls with disjoint buffers, cancellation
  between calls, owner lifetime, allocation failures and exception cleanup.
* The private adapter may decline unsupported requests with `NotImplemented`
  before mutation. Keep invalid descriptors and overlaps as `ValueError`,
  allocation errors as `MemoryError` where available and execution failures
  as `RuntimeError`. Contain panics. Never retry after execution starts.
  qim3d retains original, automatic and strict modes. Keep negative strides,
  non-sampling transposes and Fortran-only storage, subclasses including memmaps, dtype
  metadata, invalid requests and unverified aliases on the reference path
  until explicitly supported. Avoid redundant scans inside the binding.

### Whole-array Python interface

Borrow one complete NumPy array per image. Make one synchronous native
call per operation on the full volume. ChunkProcessing can use windows
and rolling buffers internally to bound scratch. Keep streaming, slab
descriptors, halo management and their tests in ChunkProcessing.

For reusable plans, use `plan.workspace(shape)` to report typed scratch
requirements and `plan.apply_into(src, out, work)` for computation.
Keep the existing Dask paths, including eager filter results, lazy
threshold comparisons and OME pyramid behavior. Do not materialize a
lazy array to enable native dispatch.

### Preserve generic calls and keep specialization in ChunkProcessing

The existing whole-array functions are the right boundary. Keep one
Python call per operation. Resolve dtype once in the binding and enter
one compiled specialization. Avoid a parallel dispatch table in qim3d.
The local `_native` probe adds a leading library handle and calls the
`gaussian_zyx_into` implementation of `gaussian_into`.

The M1 probe traced 61 whole-array operation and dtype combinations
to the expected native entry with the original buffer addresses. At
64×96×128, the generic and typed UInt16 wrappers differed by under
0.3 µs in their median times for both maximum and threshold. Keep the
generic API. Prioritize reducing fixed validation and call costs for
threshold if further optimization is warranted. Retain all safety checks.

```python
threshold_into(src, level, out)
maximum_into(src, out)
minimum_into(src, out)
median_into(src, radius, out, *, boundary="zero", scratch=None)
gaussian_into(src, sigma, out, *, radius=None, scratch=None)
```

* For signed and unsigned 8/16/32-bit images, all five operations passed
  local comparisons. Bool covers the first four. Float32/64 cover all
  five with the spatial checks above. Keep threshold ranks 1–4 including
  empties, strict greater-than and direct NumPy bool stores. Spatial
  calls borrow nonempty ZYX arrays, centered
  and reflected by default in qim3d. Extrema use side 3 and median uses
  odd sides 1–63 in the current qim3d subset.
* Test input and output addresses, one native call, unchanged source,
  offset and read-only views, vector tails, singleton axes and boundaries.
  Retain `threshold-u16.json` and `maximum.json`. No image scratch for
  extrema or threshold. Preserve equality at the level and the independent
  inclusive .NET byte-mask convention.
* **Bool storage.** Document nonzero input as true, including raw bytes
  2 and 255. Require canonical 0/1 results in the supplied storage. Compare
  logical values with SciPy, which can retain noncanonical bytes in extrema.
  Test a bool view of `[2,0,255,1,1,1,1,0,0]`, both threshold levels and
  all three neighborhood operations. No conversion pass or input scan.

### Decisions requested from ChunkProcessing

Examples below use NumPy 2.5.5 and SciPy 1.18.1 on macOS arm64. Keep
different numerical conventions available to other consumers. Please
document deliberate differences even when no new variant is planned.

1. **Delivered · Matching library.** qim3d calls `open_backend(path)`
   for API revision 11 or later. The loader validates and caches complete pairs. Only the
   archived adapters still need qim3d's manual export checks. Preserve
   rejection before allocation and never retry an execution failure.
2. **Resolved · Threshold promotion.** The binding specifies source
   precision. For `x = np.array([1.0], np.float32)` and
   `level = np.float64(1 - 2**-30)`, `x > level` is true and the binding
   returns false. With `float(level)` NumPy also returns false. qim3d
   keeps NumPy scalar levels on NumPy because the mask changes.
3. **Delivered · Floating Gaussian.** Keep fused arithmetic. For positive
   smoothing weights, propagate a contributing NaN. A single infinity
   sign dominates finite contributions and opposing infinities yield NaN.
   Exclude zero-weight taps. Test a finite constant near the type maximum
   to detect avoidable overflow from adding symmetric samples before
   weighting. Document unsupported ranges explicitly.
4. **Delivered · Floating neighborhoods.** For Float32/64 extrema and median,
   propagate any active NaN, regardless of its sign or payload.
   Order infinities numerically. For equal zero extrema prefer −0 for
   minimum and +0 for maximum when both signs occur. Use −0 before +0
   for the upper median. Test equivalent dense, separable and sparse
   supports, reversed traversal and excluded NaNs. Retain the shared
   total-order variant for consumers that need it.

   For reflected size 3 on Float64
   shape (1,1,3), `[1, NaN, 2]` gives maximum `[1,2,2]` in SciPy and three
   NaNs in ChunkProcessing. The adopted result is three NaNs for either
   NaN sign. On `[+0,-0,+0]` SciPy gives `[-0,+0,+0]`
   and native gives three positive zeros. Compare NaN positions, sign bits,
   infinities and repeated equal values along every axis on each build.
   Include constant exteriors that round to negative zero. For an all-zero
   Float32 (1,2,2) image and size 2, minimum with `cval=-0.0` produced
   four negative zeros in Rust and four positive zeros in SciPy.
   Preserve scratch bounds and avoid scanning the image to select a path.
5. **Resolved · Median singleton axes.** For UInt16 `[4,7,9]` of shape (1,1,3),
   `median_into(src, 1, out, boundary="zero")` gives `[4,7,7]` because it
   ignores singleton axes. SciPy size 3 with constant zero gives `[0,0,0]`.
   The new plan includes all real axes and returns the SciPy result.
   Keep both variants. Test one and two singleton axes,
   both reflected and zero boundaries. The existing reduction is valid
   for reflected odd cubes.
6. **Accepted · Linear resize rounding.** For UInt16 `[0,1]` of shape (1,1,2),
   `ndimage.zoom(src, (1,1,1.5), order=1)` yields `[0,1,1]` while
   `resize_into(src, out, mode="linear")` yields `[0,0,1]`. Keep the
   ties-to-even convention. Allow one level at an integer half tie. Test
   both signs and saturation separately from coordinate and boundary errors.
7. **Resolved by zoom_plan · Nearest resize endpoints.** Use
   `src = np.arange(8, dtype=np.uint16).reshape(1, 1, 8)`.
   With default constant exterior, the final sample of
   `ndimage.zoom(src, (1, 1, 26/8), order=0)` is 0 on the pinned build.
   `resize_into(src, out, mode="nearest")` with output shape (1,1,26)
   returns 7 there. The computed coordinate `(7/25)*25` is just above 7
   and Rust clamps to the endpoint. Keep clamping for the existing API.
   Test the SciPy zoom variant with and without clamping at physical
   boundaries. For UInt16 ramps of shape (1,1,w), w = 2…26 and output
   widths n = 1…27, compare all voxels using zoom factor n/w. Of 675
   shape pairs, 6 differed for nearest and 155 for linear on this build.

## P1 segmentation workflow

Use this unchanged public example as the first cross-project acceptance
test. Run both backends on the same nonconstant UInt16 fixture containing
separated objects and a late bridge. Record actual dispatch for every
stage, including boxes. The strict switch covers filters, labels and boxes. Estimation remains
in scikit-image. Both routes reproduced the expected result on the spatial release.

```python
import numpy as np
import qim3d

volume = np.zeros((13, 17, 23), dtype=np.uint16)
volume[1:12, 2:6, 2:6] = 40000
volume[1:12, 2:6, 10:14] = 40000
volume[9:12, 2:6, 6:10] = 40000
volume[3:9, 10:15, 15:21] = 40000

smooth = qim3d.filters.Gaussian(sigma=1.0)(volume)
level = qim3d.operations.threshold(smooth, method="otsu")
mask = qim3d.filters.Threshold(level)(smooth)
objects = qim3d.segmentation.connected_components(mask, connectivity=1)
boxes = objects.get_bounding_box()
```

On the pinned M1 reference, expect level 13775.0, 568 foreground voxels
and sizes [4515, 396, 172] including background. The first eight planes
alone have three objects. The final boxes in ZYX slice notation are
`[1:12, 2:6, 2:14]` and `[3:9, 10:15, 15:21]`. Compare intermediate
arrays against the original on each platform as well as these summaries.
Rust at the tested pin matched the smoothing and histogram exactly but
returned 14030 for Otsu. Using 13775 gave exact mask and label parity.
Check the scalar level itself even when two splits yield identical masks.

**Resolved in qim3d** — The estimator returns a Python float. For
in-range integral Python floats on integer arrays qim3d passes a private
integer level while preserving the original parameter. The estimator
itself remains separate. Test 0.0, equality at 13775.0 and 65535.0.

### Gaussian smoothing

Preserve the delivered `gaussian_into` interface above, scalar or ZYX
sigma, explicit nonnegative radius, default floor(4σ + 0.5), order zero,
half-sample reflection and matching output. qim3d maps sigma ≤ 1e-15
to zero for eligible nonnegative sigmas. A fully skipped call still
writes the destination. Preserve zero-radius active passes.

Allow at most two typed XY scratch planes for three active axes, one for
two axes and none otherwise, plus O(sum of tap lengths) plan storage.
Round to output dtype after **each** Z, Y, X pass, including truncation
toward zero on signed images. Keep XYZ zero-exterior behavior separate.
Use ChunkProcessing's Float64 fused multiply-add at every radius.
No SciPy-specific accumulation mode is needed. The M1 SciPy reference
uses some separately rounded products at radius 10 and above.

**Acceptance** — Test `gaussian-3d.json` and `gaussian-singletons.json`,
preferring the exact `fused` field when supplied. For example, a UInt16
singleton of 255 at σ = 3 gives native 255 and SciPy 254 on the tested
build. Compare anisotropic smoothing, radii 0, 9, 10 and wide kernels,
signed extremes and skipped axes. Require exact agreement with sequential
native passes. For comparisons to SciPy use an absolute budget of one
level per active integer smoothing pass, with no relative tolerance.
Report the maximum difference. Keep exact identities and check discrete
downstream decisions separately.

### Counts and Otsu

```text
histogram_into(src, bins, *, step=None)
otsu_level(bins, first_value) -> int
```

Use existing typed histograms for UInt8, Int8, UInt16
and Int16. Start with full dense data and coarseness 1. Overwrite 256 or
65,536 UInt64 bins from the type minimum (2 or 512 KiB per worker).
For stepped reads, sample on the lattice anchored
at zero, matching `volume[::sz, ::sy, ::sx]` without a contiguous copy.
Check overflow before mutating counts.

Return the **intensity** of the first maximizing split, including its
signed offset. Trim outer empty bins, retain interior gaps and match the
pinned scikit-image count precision, cumulative sums and tie breaking.
Budget O(bins) work. Current Rust midpoint Otsu returns 5 for [0,0,0,10],
where qim3d returns 0.0. Preserve constant-image ValueError, coarseness
validation, warning behavior and float conversion in Python. Test signed
extremes, sparse gaps, ties, high counts beyond exact Float32 integers,
and uneven sampling steps against `tests/operations`.

### Components and boxes (delivered)

```text
label_workspace_len(shape_zyx, connectivity) -> int
label_into(src, connectivity, labels, parents) -> count
boxes_into(labels, max_label, starts, stops, present)
```

The release supports full-domain 3D Boolean and scalar masks with nonzero foreground.
Require exact first-occurrence ZYX numbering, zero background and final
signed Int32 labels for N < 2³¹ − 2 on the pinned SciPy. A checked UInt32
view of disjoint Int32 output is acceptable when **all** provisional and
final IDs fit. Avoid a label cast. Use at most ceil(N/2)+1 UInt32 parents
for the existing kernel. Retain the Intp path for larger inputs and connectivities 1, 2 and 3 (6, 18 and 26 neighbors).

Write Intp start and exclusive stop tables of shape (max_label, 3) and
one bool presence flag per positive ID. qim3d constructs slices or None,
retains `ConnectedComponents`, lazy sizes including background, index
checks, crops and filtering with gaps. Test `label-bridge.json`, diagonal
contacts, byte 255, all-background, labels with gaps and a last-plane
bridge. Compare exact labels and boxes, including repeated calls after
public label changes. Full-domain labels and union state are a global
cost. **P2** Consider `box_into(labels, index, start, stop) -> bool` for
a single positive ID with two caller-owned Intp triples. Match the
corresponding row of boxes_into, including missing IDs. Test a large
sparse ID without allocating preceding rows. Separately investigate
reducing the worst-case parent reservation without an extra mask pass.
On the benchmark mask the parent array added 1.50 MiB.

## P1 · Local filters and morphology

### Delivered plans and remaining work

```text
median_plan(dtype, size=None, footprint=None, origin=0, boundary="reflect", cval=0)
grey_plan(kind, dtype, footprint=None, origin=0, boundary="reflect", cval=0, *, size=None, axes=None, structure=None)
```

Keep these whole-array plans for 2D and 3D Boolean, integer and floating
arrays. Use the upper middle vote, repeated edges, shifted anchors,
reversed dilation and typed subtraction. qim3d implements Boolean hats
with XOR against opening or closing in the destination. Preserve the
separate StackProcessing directional binary operators.

**Delivered · Dense rectangles.** The current `grey_plan` dispatches full
rectangles with any extent above three to a separable implementation.
qim3d uses this in auto. Keep shifted and even supports, all five modes,
bounded line scratch and the separate sparse kernel.

**Revised · Dtype policy.** Retire the general `output_dtype` request.
qim3d and NumPy own casts and output selection. Add native mixed pairs
only for demonstrated precision or memory needs. The spatial release supplies mixed Gaussian smoothing for borrowed
UInt8/16 YX or ZYX to Float32/64 with a single scratch line. qim3d
detects the matching pair of adapter and library. Keep the unit impulse
test at the center of a 9³ zero array with σ = 1. It gives about
0.063494 in Float32. Filtering into UInt16 and then casting loses it.

**Delivered · Mixed Gaussian performance and axes.** The updated line
passes reached 2.09× and 1.73× original qim3d for UInt16 to Float32 and
Float64 (M1, 64×96×128, σ = 1). Both use automatic dispatch. Keep
the optimized line workspace and ordered Gaussian passes. For reversed
axes, qim3d normalizes median and sparse rank footprints to SciPy's
array order. No change to the shared axis convention is required.
For example, compare `median_filter(a, (4,3), axes=(2,0), origin=(1,-1))`
with size (4,3) and origin (−1,1) on axes (0,2) on SciPy 1.18.1.

**Delivered · Non-flat morphology.** All six operations use
`grey_plan(..., structure=heights)` on compatible 3D arrays. qim3d checks
the active height range against the source, exterior votes and each
pass before dispatch. The default typed binding wraps integer stores.

**Delivered upstream · Widened non-flat morphology.** ChunkProcessing
`366d8a7` adds `grey_plan(..., structure=..., arithmetic="wide")` for
signed and unsigned 8–32 bit images with integral heights. It uses Int64
through both passes and the top-hat difference, saturating once at the
destination. Query `plan.workspace_dtype` and `plan.workspace_bytes(shape)`
for the widened row cache. qim3d uses this profile in auto and require
with revision 2. The reference path can still wrap.

For UInt8 [0,1,2] and heights [0,4,0], the exact erosion is [−4,−3,−2].
The widened UInt8 result is [0,0,0]. SciPy gave [0,0,1] and the default
wrapping kernel gives [252,253,254]. For constant UInt32 100 and heights
[0,0,4], the correct center is 96 even though the pinned SciPy gave 100.
These differences are intentional under the proposed rule.

**Delivered · Per-axis extrema.** Accept a mode per selected axis in
`grey_plan("minimum" | "maximum", dtype, size=..., boundary=..., axes=...)`
for separable rectangles. Use the existing supported YX/ZYX dtypes,
caller destination and bounded line workspace. Compare shifted even
supports on axes (2,0), nonzero cval, singleton and length-two axes
against ndimage. Preserve rejection for sparse footprints.

**Acceptance** — A positive singleton 7 stays 7 under reflected median.
For C-order 1…8 in 2³, size 2 gives 5 at the far corner. Test asymmetric
impulses, larger-than-image footprints, guards, short scratch and
`output=` identity. Check all six `tests/morphology` families.
`filters.tophat` computes input minus scikit-image white top hat with a
Euclidean ball, radius 3 by default, optionally inverting before and
after for bright backgrounds. Check this expression separately from
`morphology.white_tophat`, including Boolean subtraction errors.
`remove_background` defaults to median side 2 followed by this ball path.

### Sobel magnitude

```text
sobel_magnitude_into(src, out, work=None, *, directional="wrap")
```

**Delivered** for Float32/64 rank 2 and 3. Preserve reflected derivatives,
unnormalized smoothing and typed directions. Check unit ramps (8 in 2D
and 32 in 3D), constant and signed inputs, and degenerate dimensions.

**Delivered · Integer promotion.** The binding stores square roots
directly into Float16/32/64 for signed and unsigned 8/16/32 bit inputs.
Keep the explicit wrap and saturation variants for 32-bit directions.
With revision 2, qim3d requests `directional="wide"` in auto and require.
Int64 directions and UInt128 squared sums give equal magnitudes on
opposite ramps. This choice requires no SciPy probe.

### One Gaussian derivative destination (delivered)

Preserve `gaussian_into(src, sigma, out, *, order=0, radius=None,
scratch=None, boundary="reflect", cval=0)` or an equivalent one-output
operation. Start with one first partial on native C-order Float32/64
YX and ZYX arrays in nearest and reflect modes. Preserve derivative
sign, repeated edge taps, per-axis sigma, explicit radii, typed ZYX
intermediates and the sampled derivative definition.
`gaussian_derivative_into(src, sigma, out, *, order, axes=None, radius=None,
boundary="reflect", cval=0, scratch=None)` now covers mixed orders 0–6 on
Float32/64 with one typed line. Accept read-only sources and disjoint same-type
outputs. Use the existing Gaussian workspace bound. Test signed ramps,
impulses, physical edges and per-axis orders against SciPy within 2e-5
(Float32) or 1e-10 (Float64) on normalized images. Verify output identity
and no unused gradient images. The current three-component binding works
for a whole gradient but would allocate two unnecessary volumes for
`filters.gaussian(..., order=(1, 0, 0))`.

**Delivered · Integer sources with floating output.** Revision 2 accepts
borrowed integer YX and ZYX inputs with explicit Float32/64 destinations.
Matching integer destinations are available in `ee442cf`. Use signed
Float64 rolling intermediates across all active axes. Round once to
nearest even and saturate at the end. Preserve qim3d's public dtype selection. Never wrap negative
derivatives into unsigned intensities between passes.

Use the floating destination as intermediate storage when possible.
For integer output, report the bounded scratch needed to avoid a cast
volume. Compare with direct Float64 convolution of the sampled derivative
taps on small fixtures. Include opposed ramps, impulses, axis permutations,
mixed orders, skipped axes and a negative first pass followed by smoothing.
Check the sign and amplitude before the final conversion.

## P2 · Geometry and resampling

**Delivered · Exterior weights.** In the existing `sample_into` and
`affine_plan` linear nearest-exterior paths, clamp tap indices while
preserving the fractional component of finite coordinates even beyond
[−1, n]. Test UInt16
`a = np.random.default_rng(42).integers(0, 65536, (5,6,9), dtype="u2")`
and `coords = np.array([[5.1], [4.5], [-0.6]])`. Check the exact
coordinates from `shear3d(a, 2, -3, 1, 2, -1, 3)` at (4,3,2) too.
Before the host correction the shear gave 27736 where SciPy gave 27735.
Compare both signs, repeated edge taps and all integer output types.
Keep the borrowed Float64 fields immutable and avoid additional image
storage. Only the legacy qim3d route retains the correction.

**Delivered · Regular shear without fields.** Keep
`shear_plan(shape, dtype, shifts_zyx, order=1, boundary="nearest")`.
Use a 3×3 integer matrix indexed by displaced and driving axis, diagonal
zero. Add the two NumPy linspace shifts in X,Y,Z order excluding the
displaced axis, with exact endpoints and singleton start −shift. Accept
the existing ZYX sampling types and destinations. Require one borrowed
call, at most O(Z+Y+X) coordinate storage and exact integer agreement
for non-binary steps, negative shifts and both interpolation orders.

**Delivered interfaces**

```text
zoom_plan(input_shape, output_shape, dtype, order, mode, cval, grid_mode) -> plan
affine_plan(input_shape, output_shape, dtype, matrix, offset, order, mode, cval) -> plan
rotate_plan(input_shape, dtype, angle, axes, reshape, order, mode, cval) -> plan
sample_into(src, coords, order, mode, cval, out)
```

Cover 2D and 3D UInt8, UInt16, Float32 and Float64 first. Orders 0 and
1, matching output dtype, nearest, constant and grid-constant boundaries.
Use Float64 coordinates in array order. Supply output coordinates as
individual arrays or a single array with a leading coordinate axis.
For channel-last slices, support independent scalar planes or explicit
channel stride. Never treat channels as spatial axes. Keep seeds and
random plane selection in qim3d.

* Match SciPy zoom output sizes `round(input_length * factor)`, endpoint
  spacing when grid mode is off and pixel-center mapping when on. Test half
  ties, singleton input and output, exact last-index access, coordinates
  just outside, odd shapes and integer rounding. Preserve each current
  OME-Zarr block's own coordinate system and final crop.
* Match inverse affine mapping, rotation centers, expanded shapes and
  exterior fill, including samples exactly at the final index.
  Test identity, a 90° turn, oblique rotations and seeded rectangular
  slices. Check `tests/operations/test_warping.py` and mesh preprocessing.
* Generate regular coordinates inside the kernel. For nonlinear warps
  prefer internal coordinate generation where practical. A 3D Float64
  coordinate field alone costs 24N bytes. Avoid dense coordinate volumes
  for zoom or affine. Orders 2–5 are integrated on floating inputs
  using `prefilter=True`, one Float64 coefficient field and no additional
  padded input copy.

**Delivered · Integer splines.** Revision 2 extends `prefilter=True`
on zoom_plan, sample_into and compatible affine plans to 2D and 3D
integer images. Borrow aligned native
C-order arrays and write the final same-type output once. Reuse the
floating coefficient bound. Keep coefficients and accumulation in
Float64, round once to nearest and saturate to the destination range.
Use the existing sampling convention of ties away from zero. Test
orders 2–5 against an independent high-precision spline evaluation on
small fixtures. Include exact knots, half ties of both signs, overshoot,
impulses, ramps, negative coordinates and every supported exterior.
Distinguish a tie affected by floating rounding from an incorrect
coordinate, boundary or saturation rule.

## P2 · Reductions, derivatives and tensor analysis

```text
threshold_from_counts(method, counts, centers) -> float
threshold_samples(method, src, step, work) -> float
positive_stats(src, mask=None) -> (count, mean, centered_sum)
```

* Cover `isodata`, `li`, `mean`, `minimum`, `triangle` and `yen` in
  addition to Otsu. Use counts only where equivalent. Define Float32/64
  range discovery, 256-bin defaults where applicable, integer centers,
  selection ties, iteration limits and failure conditions per method.
  Budget histogram state, ordered merges and any required source replay.
  Compare exact returned thresholds and exceptions to the pinned
  scikit-image calls. A small scalar error can flip a mask.
* For `features.mean_std_intensity`, select values > 0 after optional
  masking. Accumulate without gathering an image-sized array. Match NumPy
  dtype and population standard deviation (ddof 0), including empty
  selection warnings and NaNs. Existing sample variance is insufficient.
  Test [−1,0,2,4] → mean 3, std 1 and masked-out positives. Use constant
  state per worker and a tested merge order.
### Delivered analysis and remaining tensor work

The whole-array Python API now supplies `gradient_into` (sampled,
three-point and extended five-point derivatives), `hessian_into` and
`tensor_plan(dtype, sigma, rho, *, vectors="largest", method="centered4")`.
qim3d selects `vectors="smallest"` or `"full"` with `method="gaussian"`.
Keep accepting disjoint contiguous fields in descending eigenvalue order,
including views with a reversed leading eigenpair axis. This allows
ascending results in qim3d without a second output allocation.
This keeps sampled nearest-edge derivatives. The five-point comparison
runs privately. Preserve the existing shared smoothing and bounded
workspace for centered methods. Keep the XYZ vector components and
eigenvector-first public basis. Internal product order is private.

**P1 · Correct the Hessian example in the batched eigen documentation.**
At `a6a1ef9` update `spec/operations/batched-eigen.md`, `docs/API.md`
and the `symmetric_eigensystem3_into` docstring in
`bindings/python/chunkprocessing.py`. The current example interchanges
XZ and YY. Keep both storage layouts and pass these six views

```python
# hessian_into writes ZZ, ZY, ZX, YY, YX, XX.
fields = tuple(hessian[i] for i in (5, 4, 2, 3, 1, 0))
# symmetric_eigensystem3_into reads XX, XY, XZ, YY, YZ, ZZ.
cp.symmetric_eigensystem3_into(fields, out)
```

Check with a non-diagonal asymmetric-in-space fixture where XZ differs
from YY. Compare eigenvalues with Float64 LAPACK in ZYX and test the
XYZ vectors after reversing their three coordinates. The
[qim3d regression](../tests/processing/test_chunkprocessing_analysis.py)
uses a 13 × 19 × 23 normal Float32 volume, seed 42, sigma 1. The maximum
eigenvalue error divided by each matrix's largest absolute entry fell
from 1.8954 with `tuple(reversed(hessian))` to 1.03e−7 with this mapping.
No binding or storage change is required.

**P2 · Tensor performance and degenerate cases.** Keep
`plan.apply_into(src, values, vectors, work=None)` on borrowed Float32/64
ZYX inputs with separate output components, ascending eigenvalues and
no six-volume temporary. Profile integration and diagonalization. Test
both basis sizes with seeded noise on and off, constant fields,
axis-aligned ramps, oblique fibers, repeated eigenvalues and near ties.
For separated eigenvalues check projectors, residuals and public signs.
For ties and zero components document how to obtain structure-tensor
0.3.4's NaN and basis conventions if feasible. Its constant-field result
can contain NaNs where Rust returns a finite basis. Benchmark against
original qim3d including output allocation. Automatic dispatch remains
on the reference path because of these differences and current timing.

Investigate the new cubic solver with Jacobi fallback **inside**
`array_filters/analysis.rs` at `Analysis::finish` (the per-voxel
`dense_eigen3` call). The existing six accumulation destinations are
already in XX, XY, XZ, YY, YZ, ZZ order. Load one matrix before overwriting
its slots. Solve once for the three values and compute only the requested
rows. Preserve the current tensor plan's ascending order, sign convention,
nearest edges and five-plane sampled workspace. Support Float32 and
Float64 without narrowing. The default seeded qim3d path uses Float64.
Check clustered roots, near-isotropic and rank-one cases with residuals
and subspace projectors. Profile integration separately and compare
the whole operation with [the consumer benchmark](CHUNKPROCESSING_RESULTS.md#batched-symmetric-eigensystems).
Keep the standalone StackProcessing APIs unchanged.

## P2 · Global segmentation and thickness

```text
edt_into(mask, distances, work)
peak_mask_into(distance, labels, min_distance, out, work)
watershed_into(distance, markers, mask, out, work)
local_thickness_into(mask, scale, region_mask, out, work)
```

* **EDT (delivered)** — Keep 3D Boolean and scalar masks, nonzero foreground, unit spacing,
  exact unsigned Euclidean distance to zero in Float64. Match SciPy's
  degenerate all-foreground behavior and zero background. No radius cutoff,
  sign or virtual Z padding. Rust's signed band cannot substitute. Reuse
  the final distance field where possible plus line scratch. Report any
  extra full-domain fields and axis passes. Test all-zero, all-one,
  single-voxel, diagonal and long-range nearest sites.
* **Watershed** — Preserve qim3d's at-most-two-unique-values validation.
  First cover Boolean and 0/1 input. Match scikit-image `peak_local_max`
  with original label values, min_distance default 5, border exclusion,
  spacing and plateau ties. Write a Boolean peak mask and label it with
  face connectivity. Flood in order of negative distance under the
  original mask, connectivity one, no compactness or watershed lines.
  Read the distance field directly in reverse priority. Preserve marker
  IDs, label dtype and qim3d's `len(unique(labels)) - 1`. Budget candidate
  and priority queues up to domain size. Test equal minima, touching
  spheres, missing markers, boundary peaks and exact labels in
  `tests/segmentation`.
* **Local thickness** — Match localthickness 0.1.3 and edt 3.1.2 on 2D
  and 3D Boolean inputs before expanding types. Verify the initial
  distance separately against edt. Follow weighted max updates over face,
  edge and corner groups with the same radius-dependent selection. Return
  radii and reference dtype. Start with scale 1, then preserve scaled
  nearest sampling, boundary extension, linear upsampling, rescaling and
  mask order. Keep automatic Otsu and visualization in qim3d. Test disks,
  ellipsoids, contacts, holes, thin borders, masks and scale 0.5. Budget
  the working field, rolling planes and repeated global passes. Never
  assume one fixed local halo solves the complete iteration.

## P3 · Remaining consumers and coverage

| Requested interface | Numerical and memory contract | Acceptance |
|---|---|---|
| `dog_candidates(src, min_sigma, max_sigma, sigma_ratio, threshold, threshold_rel, overlap, exclude_border)` | Start with 3D UInt8, UInt16 and Float32 and scalar scales. Match scikit-image intensity conversion, reflected Gaussian scale space, difference divided by ratio minus one, peak ordering and overlap pruning. Use rolling scales plus checked variable candidate storage and replay for global thresholds. Return ordered Z,Y,X,sigma rows. | Compare empty, bright, border, overlapping and equal-score cases. qim3d keeps inversion and sigma × √3. Check both table and Boolean raster. |
| `spheres_into(rows_zyxr, out)` | Write the union of closed spheres into a 3D Boolean volume using clipped bounds and global coordinates. No per-sphere index volume. | Compare every voxel for fractional radii, tangency, clipped spheres and overlaps. |
| `profile_into(image, src_yx, dst_yx, out)` | Match scikit-image profile_line on 2D and trailing channels, linewidth 1, reflected interpolation, inclusive endpoints and default type-dependent order. Use line-sized storage. | Compare sample count, dtype, reversed and oblique lines and excursions outside. |
| `lab_to_rgb_into(lab, rgb)` | Optional small Float64 triples with scikit-image defaults, clipping and warnings. Constant scratch. May instead remain a visualization dependency. | Verify existing segmentation palettes, gamut extremes and neutral colors. |
| `overlay_u8_into(background, foreground, alpha, hide_black, out)` | Optional optimization for packed H×W×3 after qim3d normalization. Skip black when requested, clip then truncate. Avoid per-pixel Python and mask expansion. Keep independent .NET component planes. | Verify zero and unit alpha, channel order, black pixels and rounding against `overlay_rgb_images`. |

For full compatibility also inventory the remaining accepted SciPy
keywords, modes, dtype conversions, 2D and 4D use, legal aliasing, metadata,
strided arrays and unusual inputs against each supported dependency build.
Expand one proven combination at a time. The existing whole-volume
`correlate_into(src, weights, out)` is a private benchmark control with odd
Float32 taps in supplied order, zero exterior and no pixel scratch. Verify
[10,20,30] with taps [1,2,3] gives [80,140,80].

The real FFT plan at `14dcd12` covers the new Float32
[translation estimator](CHUNKPROCESSING_FFT.md). No further FFT work
is needed for removing direct SciPy imports. A possible later improvement
for CT data is to accept dense read-only UInt8 and UInt16 inputs in
`plan.forward_into(src, spectrum, work)`. Convert samples to Float32
within line workspace, preserving the existing packed Complex64 output
and ownership rules. Compare the spectrum against an explicit Float32
reference on odd and even widths, check known shifts and verify no
volume-sized conversion buffer. Keep this optional until measured.

## Acceptance for every delivery

1. Specify the exact subset, reference version, output dtype, errors,
   input shape, number of passes and peak workspace **before** code.
   Add a failing shared fixture first. Include non-cubic, singleton, empty,
   constant, extreme, physical boundary, invalid and alias cases.
2. Check integer outputs against the chosen mathematical and conversion
   rules exactly. Keep SciPy comparisons as regression evidence. Document
   intentional differences with input, expected result and independent
   justification. Keep masks, canonical bytes, finite ranks, label IDs and
   threshold comparisons exact for identical inputs. For finite Float32 Gaussian and normalized Float32
   correlation use absolute error ≤ 1e-6 + 1e-6 × |reference|, as in the
   upstream fixtures. For other floating kernels start with the upstream
   CPU comparison budgets of 1e-5 absolute plus relative for Float32 and
   1e-10 each for Float64 on well-scaled fixtures. Tighten or justify
   per operation before implementation. Check NaN locations, infinities,
   signed zero and downstream discrete choices separately.
3. Prove Python dispatch, fallback before writes, guard preservation,
   actual pointers, output identity, no retries after partial failure and
   input immutability. Check one native call per whole image, oversized
   radii, disjoint concurrent calls and scratch use as depth grows.
4. Benchmark release builds through unchanged qim3d calls against the
   **original qim3d** implementation. Verify whole outputs before reporting.
   Include the [existing shapes](CHUNKPROCESSING_RESULTS.md), fresh and
   reused outputs, native call count, warm-up, median speedup, thread
   settings, allocation counts, copied bytes, live owners, scratch and
   peak RSS. Report global state separately from bounded local storage.
   A fast Rust microbenchmark alone cannot justify enabling dispatch.
5. Supply wheel tests and a versioned list of supported combinations,
   exclusions and fixtures. qim3d will test class/function parity,
   pipeline state, Dask execution, strict route coverage and imports with
   and without the wheel. Follow the [backend coverage checks](CHUNKPROCESSING_COVERAGE.md#verifying-backend-coverage)
   for each supported operation.
