# Python bindings and kernels requested from ChunkProcessing

**For the ChunkProcessing development thread · 20 December 2026**

Tested qim3d `af59c52` plus this integration with the **working tree**
of ChunkProcessing `81f978d`, including the uncommitted array filters.
See the [results](CHUNKPROCESSING_RESULTS.md) for earlier test revisions.
Keep StackProcessing's storage, scheduling, numerical conventions and
existing .NET calls intact. Implement the native work in ChunkProcessing.
qim3d will own dispatch, validation, defaults, classes, metadata, saved
outputs, warnings, Dask and fallback. No new public qim3d arguments.

**Delivered and integrated** — General min, max and median, including
even supports and shifted footprints, all six flat grayscale operations,
Gaussian smoothing in five boundary modes and reflected Float32/64 Sobel.
See the [current subsets](CHUNKPROCESSING.md) and
[earlier inventory](CHUNKPROCESSING_COVERAGE.md). The next filter
priorities are dense rectangle speed, integer Sobel and typed outputs.
The goal is to replace image-processing calls made directly by qim3d.
Other packages can continue to use SciPy.

## What blocks removing direct SciPy use

The `53c4ba2` AST scan of runtime Python under `qim3d/` found 32 call sites in
12 modules, all using `scipy.ndimage`. These counts describe source
coverage at that revision. The current filters share a lazy fallback
helper, so counting literal call expressions misses those calls. Of 18 distinct
functions, 11 now have partial native coverage including Sobel magnitude. Threshold replaces a NumPy comparison.

| Area | Functions / calls | Outstanding work for full-volume Python calls |
|---|---:|---|
| Gaussian, maximum, minimum, median | 4 / 4 | Cover Gaussian derivatives, arbitrary pass order, selected axes for rank filters, per-axis modes, exceptional floats and output conversions. Keep unsupported layouts and alias handling in qim3d. |
| Sobel | 1 / 3 | Integer intermediate arithmetic and square-root promotion are outstanding. |
| Grayscale morphology | 6 / 6 | Specialize large rectangles. Non-flat structures, axis subsets and mixed output dtypes still need support. |
| Geometry | 3 / 13 | Six `zoom`, six `map_coordinates` and one `rotate` call. Cover endpoint and grid modes, outside samples, rotation shape, coordinate arrays and interpolation orders. See the resize counterexamples below. |
| Components | 3 / 5 | Bind six-connected labeling, extend to 18 and 26 neighbors, and provide `find_objects` bounds with gaps. qim3d can map `generate_binary_structure` to connectivity directly. |
| Distance | 1 / 1 | Expose a full unsigned Float64 Euclidean distance transform to background. The signed, truncated Float32 band has different values and coverage. |

For this narrower goal, prioritize these rows over Otsu estimation, tensor
analysis or watershed flooding. Those operations use other libraries.
Keep the existing `method="scipy.ndimage"` morphology argument compatible.
Eligible calls prefer ChunkProcessing when configured. A subprocess with
SciPy blocked executes native filters and morphology. Unsupported and
large dense cases still use SciPy in auto. Keep testing other modules
independently, allowing third-party packages to use SciPy.

## Floating-point eligibility and 2D storage

No new 2D binding is required for these filters. qim3d borrows YX as
1×Y×X without copying and skips Z for Gaussian. Preserve that option,
including zero stride on the singleton axis and one XY scratch plane
for two active Gaussian passes. For constant median, count votes on
real singleton axes when requested, but omit the synthetic Z axis.

**P1 · Avoid repeated reads.** The current float checks in qim3d take
two or three scalar reductions per eligible spatial call. On 64×96×128
mixed-sign data they cost about 0.12 ms for Float32 and 0.24 ms for
Float64 on the tested M1. Prefer the compatible numerical variants
described below. If a separate check remains necessary, consider a
whole-array `float_bounds(src)` returning finite min/max, a nonfinite
flag and a negative-zero flag in one pass. No image-sized mask, no
retained state and no output mutation. Test both precisions, signed
zeros, both infinities, NaNs, extreme magnitudes and read-only views.
Compare end-to-end times including the additional binding call before
adopting it. Never reuse eligibility results across mutable calls.

## Boundary options requested for qim3d

Keep the efficient standalone defaults. Expose compatible alternatives
on whole-array Python calls, with the same borrowed storage and scratch
bounds. qim3d will select them explicitly, even when they take longer.
Apply the chosen rule at physical edges without assembling a padded
image. Until an option is available, unsupported calls stay on SciPy.

* **Delivered.** Keep `median_into(..., mode="reflect")`. qim3d selects
  it for the default and explicit reflection. The standalone `"zero"`
  option matches explicit constant zero on volumes without singleton
  axes. Size-three extrema already match reflection by clipping.
  `gaussian_zyx_into` already provides the required reflected Gaussian.
* **Delivered.** `median_plan` and `grey_plan` handle all five modes,
  including constant votes on singleton axes. The new whole-array Sobel
  gives the reflected, unnormalized magnitude for both float types.
* **Delivered.** `gaussian_into(src, sigma, out, *, radius=None,
  scratch=None, mode="reflect", cval=0)` supports reflect, nearest,
  constant, mirror and wrap with typed ZYX passes. Keep those guarantees
  when adding derivatives and per-axis mode sequences.
* **P2 · Geometry.** Expose the zoom, sampling and affine modes below,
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
| P0 | Matching wheel and scalar contracts | Detect incompatible builds at load time. Verify fused Gaussian fixtures and retain typed scalar comparisons. |
| P1 | Gaussian → Otsu → strict mask → labels and boxes | Expose existing kernels, add estimator semantics and signed labels. |
| P1 | Large dense extrema and morphology, integer Sobel, typed outputs | Preserve the new whole-array API and add the cases below. |
| P2 | Interpolation, transforms, remaining estimators, Gaussian derivatives and tensors | Match coordinates, precision, pass order and public output layout. |
| P2 | Exact distance, peak selection, watershed and local thickness | Implement global algorithms with explicit memory bounds and passes. |
| P3 | Blob detection, profiles, color, wider dtype and argument coverage | Close remaining image-library calls and test complete workflows. |

Stages are independently deliverable. A matching local probe is useful
before wheels are ready. Each signature below is a **requested private
Python interface** unless identified as existing. A compiled Python wrapper
may call safe Rust directly. No requirement to expose every operation via
C, or to ship SciPy as a dependency of ChunkProcessing.

## P0 · Binding and memory contract

Provide a separately versioned `chunkprocessing` wheel, with a matching
native build and fixed operation contracts for each release. Test CPython
3.12–3.14 on Linux, Windows and macOS without a compiler. Keep ABI checks
and test symbol availability for each wrapper/library pair. Private ABI v1
alone does not guarantee newer functions. Preserve notices, matching source
archives and the upstream release review. Leave qim3d's MIT license intact.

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
  transposes, Fortran-only storage, subclasses including memmaps, dtype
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
median_into(src, radius, out, *, mode="zero", scratch=None)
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

1. **P0 · Matching library.** Provide `load(path) -> handle | None` for the
   complete scalar release or an equivalent wheel check. A v1 library
   with just `cp_v1_threshold` can pass today's probe and fail later with
   `AttributeError`. Verify all required exports once before allocating or
   writing output. Test missing and mismatched builds as well as a matching
   build. This lets qim3d drop its temporary use of `_TYPES` and
   `_threshold_name`. Never classify execution errors as unavailability.
2. **Resolved · Threshold promotion.** The binding specifies source
   precision. For `x = np.array([1.0], np.float32)` and
   `level = np.float64(1 - 2**-30)`, `x > level` is true and the binding
   returns false. With `float(level)` NumPy also returns false. qim3d
   keeps NumPy scalar levels on NumPy because the mask changes.
3. **P1 · Floating Gaussian.** The fused rounding policy is accepted.
   Define a variant for nonfinite Float32/64 and overflowing intermediates
   before enabling arbitrary floating arrays without an eligibility scan.
4. **P1 · Floating neighborhoods.** Consider a SciPy-compatible option on
   `maximum_into`, `minimum_into` and `median_into` for Float32/64, or
   document the limits of total ordering. For reflected size 3 on Float64
   shape (1,1,3), `[1, NaN, 2]` gives maximum `[1,2,2]` in SciPy and three
   NaNs in ChunkProcessing. On `[+0,-0,+0]` SciPy gives `[-0,+0,+0]`
   and native gives three positive zeros. Compare NaN positions, sign bits,
   infinities and repeated equal values along every axis on each build.
   Include constant exteriors that round to negative zero. For an all-zero
   Float32 (1,2,2) image and size 2, minimum with `cval=-0.0` produced
   four negative zeros in Rust and four positive zeros in SciPy.
   Preserve scratch bounds and avoid scanning the image to select a path.
5. **Resolved · Median singleton axes.** For UInt16 `[4,7,9]` of shape (1,1,3),
   `median_into(src, 1, out, mode="zero")` gives `[4,7,7]` because it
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
7. **P2 · Nearest resize endpoints.** Use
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
stage, including boxes. The strict switch checks filters and morphology. Estimation, labels and boxes still need their
own dispatch checks.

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

### Components and boxes

```text
label_workspace_len(shape_zyx, connectivity) -> int
label_into(src, connectivity, labels, parents) -> count
boxes_into(labels, max_label, starts, stops, present)
```

Start with dense full-domain 3D bool/UInt8, nonzero foreground,
connectivity 1 (six faces). Bind `objects::connected_components_into`.
Require exact first-occurrence ZYX numbering, zero background and final
signed Int32 labels for N < 2³¹ − 2 on the pinned SciPy. A checked UInt32
view of disjoint Int32 output is acceptable when **all** provisional and
final IDs fit. Avoid a label cast. Use at most ceil(N/2)+1 UInt32 parents
for the existing kernel. Add the reference Intp path for larger inputs,
then connectivities 2 and 3 (18 and 26 neighbors) and other nonzero
scalar inputs. Recompute bounds for each variant.

Write Intp start and exclusive stop tables of shape (max_label, 3) and
one bool presence flag per positive ID. qim3d constructs slices or None,
retains `ConnectedComponents`, lazy sizes including background, index
checks, crops and filtering with gaps. Test `label-bridge.json`, diagonal
contacts, byte 255, all-background, labels with gaps and a last-plane
bridge. Compare exact labels and boxes, including repeated calls after
public label changes. Full-domain labels and union state are a global
cost.

## P1 · Local filters and morphology

### Delivered plans and remaining work

```text
median_plan(dtype, size=None, footprint=None, origin=0, mode="reflect", cval=0)
grey_plan(kind, dtype, footprint=None, origin=0, mode="reflect", cval=0, *, size=None)
```

Keep these whole-array plans for 2D and 3D Boolean, integer and floating
arrays. Use the upper middle vote, repeated edges, shifted anchors,
reversed dilation and typed subtraction. qim3d implements Boolean hats
with XOR against opening or closing in the destination. Preserve the
separate StackProcessing directional binary operators.

**P1 · Dense rectangles.** Specialize `grey_plan` internally for size
requests and all-true footprints. The current public 7³ UInt16 maximum
and opening reached only 0.46× and 0.40× original qim3d on the M1.
Avoid per-voxel enumeration and O(volume of footprint) offset arrays.
Prefer separable sliding extrema with bounded line or plane scratch.
Keep the same origin and mode in every axis, including even dilation,
and extend the intermediate afresh between stages. Compare sides
3, 5, 6, 7, 9 and 15, asymmetric rectangles, singleton axes and
shifted origins against the existing plan and SciPy. Include setup,
fresh and reused outputs, and peak scratch. Report the crossover on
multiple CPUs before changing the automatic dispatch rule.

**P1 · Output dtype and axes.** Extend the plans with optional
`output_dtype=None, axes=None` and Gaussian with `axes=None` and a typed
destination independent of source dtype. Start with UInt8 and UInt16 to
Float32/64 and the reverse. Preserve output identity and typed stores
between separable passes. Keep inputs borrowed, with no full-volume cast.
Test fractional values near truncation, negative and reversed axes,
per-axis mode sequences where accepted by SciPy, dtype-only requests
and explicit output arrays. Use SciPy as oracle for each operation.
For non-flat 3D morphology also consider `grey_plan(..., structure=...)`
with an additive or subtractive height at each active offset. Check
asymmetric heights and unsigned extremes before enabling it.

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
sobel_magnitude_into(src, out, work=None)
```

**Delivered** for Float32/64 rank 2 and 3. Preserve reflected derivatives,
unnormalized smoothing and typed directions. Check unit ramps (8 in 2D
and 32 in 3D), constant and signed inputs, and degenerate dimensions.

**P1 · Integer promotion.** Extend the same call for signed and unsigned
8, 16 and 32 bit images. Wrap each typed directional pass, square and
sum in the original dtype before applying NumPy-compatible sqrt.
Write directly to the promoted output (UInt8 → Float16, UInt16 → Float32
on this build). Test signed overflow, NaNs, ramp edges and dtype against
the original qim3d expression. Keep bounded scratch and avoid materializing
direction images. Keep the existing rank-specific axis rule and the separate `dask=True` behavior,
including its failing NumPy conversion branch, with qim3d.

## P2 · Geometry and resampling

```text
zoom_plan(input_shape, output_shape, dtype, order, mode, cval, grid_mode) -> plan
affine_plan(input_shape, output_shape, dtype, matrix, offset, order, mode, cval) -> plan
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
  exterior fill. Current Rust affine rejects the final index as exterior.
  Test identity, a 90° turn, oblique rotations and seeded rectangular
  slices. Check `tests/operations/test_warping.py` and mesh preprocessing.
* Generate regular coordinates inside the kernel. For nonlinear warps
  prefer internal coordinate generation where practical. A 3D Float64
  coordinate field alone costs 24N bytes. Avoid dense coordinate volumes
  for zoom or affine. Orders 2–5 need a separate spline
  prefilter and boundary contract with full-line dependencies.

## P2 · Reductions, derivatives and tensor analysis

```text
threshold_from_counts(method, counts, centers) -> float
threshold_samples(method, src, step, work) -> float
positive_stats(src, mask=None) -> (count, mean, centered_sum)
gaussian_axis_plan(dtype, axis, sigma, radius, order, mode) -> plan
tensor_plan(dtype, sigma, rho, full) -> plan
tensor.apply_into(src, values, vectors, work)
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
* Start with Float32/64 Gaussian orders 0 and 1 in nearest and reflect
  modes, then additional orders, active axes in requested order, skipped
  axes and typed intermediates. Reuse plans across calls. Pin correlation
  direction with an impulse and signed ramp. The current zero-exterior
  StackProcessing axis passes and finite differences are distinct.
* For 3D structure tensors use the pinned structure-tensor 0.3.4 path.
  Compute X, Y, Z Gaussian derivatives at sigma, then smooth the six
  products at rho, nearest boundaries at each stage, truncate 4. Defaults
  are 1 and 6. Keep the StackProcessing zero-exterior plan available.
  Per-axis source support grows by both radii.
* The six tensor components are private. Let Rust choose their order and
  layout for simplicity, throughput and peak memory. Prefer constructing
  and diagonalizing the tensor in one native call per volume, writing
  eigenpairs directly into the final destinations. Bound intermediate storage
  internally and publish typed workspace counts. If
  separate stages need different component orders, remap references or
  indices without copying pixels. Check that the smallest-vector path
  avoids allocating a full-volume basis or six full-volume tensor fields.
* qim3d owns the conversion of nonfloating input to Float32, optional
  seed-0 uniform noise in [0, 1e-10) and resulting Float64 promotion.
  Preserve the random sequence. Until verified,
  keep perturbed inputs on the reference path. Write ascending eigenvalues
  (3,Z,Y,X), smallest vector (3,Z,Y,X) or full basis (3,3,Z,Y,X). Permit
  separate output component views. Test constant inputs, noise on/off,
  anisotropic ramps, near-ties and the original basis axis order. Check
  eigen-equations and projectors for diagnostics. Public sign, ordering,
  degeneracy and NaN behavior must also agree before dispatch.

### P2 · Share smoothing across gradient components

Benchmark shared Gaussian smoothing for the gradient and structure
tensor plans. StackProcessing already uses this strategy internally.
Smooth once at σ, then form all three centered differences from the
same smoothed samples. For tensor analysis consume each gradient
immediately to form the six products and integrate at ρ. A common sign
reversal cancels in the outer product. For an exposed gradient, a
positive unit ramp must give +1 along its axis.

* Proposed whole-array calls are `gradient_into(src, sigma, out, *,
  method, mode="nearest", work=None)` and
  `tensor_plan(dtype, sigma, rho, full, *, method="gaussian")`.
  Compare `method="centered"` with the sampled Gaussian derivative
  (`"gaussian"`). Use 3D Float32/64, borrowed ZYX sources and disjoint
  same-dtype destinations. For gradient output accept three caller-owned
  component views in Z, Y, X order. Keep tensor intermediates private.
* Use nearest extension at both smoothing and differencing for the
  comparison. The stencil is (next − previous) / 2 in voxel units.
  Keep three smoothed XY planes internally for Z differences. Include
  one extra source neighbor beyond the Gaussian radius. Report workspace,
  peak memory and whole-call speedup over the original qim3d workflow.
  No Python plane calls or extra full-volume smoothed image.
* Measure accuracy separately from roundoff. On a Float64 unit step at
  index 64 of 129 samples, SciPy 1.18.1 with nearest edges and truncate 4
  gave peak response 0.363785 at σ = 1 for order 1 and 0.320457 for
  smoothing followed by centered differences. The shortfall was 11.9%
  at σ = 1 and 3.8% at σ = 2. Compare gradient direction on oblique
  patterns, then eigenvalues and orientation on fibers at several scales.
  Report near-degenerate cases separately. Preserve the existing
  `filters.gaussian(order=...)` semantics. Decide on tensor dispatch
  from orientation and eigenvalue evidence before changing the default.

## P2 · Global segmentation and thickness

```text
edt_into(mask, distances, work)
peak_mask_into(distance, labels, min_distance, out, work)
watershed_into(distance, markers, mask, out, work)
local_thickness_into(mask, scale, region_mask, out, work)
```

* **EDT** — Begin with 3D bool/UInt8, nonzero foreground, unit spacing,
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
[10,20,30] with taps [1,2,3] gives [80,140,80]. There is no current
public general convolution, FFT or registration requirement in qim3d.

## Acceptance for every delivery

1. Specify the exact subset, reference version, output dtype, errors,
   input shape, number of passes and peak workspace **before** code.
   Add a failing shared fixture first. Include non-cubic, singleton, empty,
   constant, extreme, physical boundary, invalid and alias cases.
2. Check integer outputs against the native contract exactly. For SciPy
   comparisons allow only the specified rounding differences for smoothing
   and interpolation. Keep masks, canonical bytes, ranks, label IDs and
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
