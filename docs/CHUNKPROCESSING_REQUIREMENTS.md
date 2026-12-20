# Python bindings and kernels requested from ChunkProcessing

**For the ChunkProcessing development thread · 20 December 2026**

Target qim3d 1.7.0 at `ace1b37` and ChunkProcessing `63de1e4`.
Keep StackProcessing's storage, scheduling, numerical conventions and
existing .NET calls intact. Implement the native work in ChunkProcessing.
qim3d will own dispatch, validation, defaults, classes, metadata, saved
outputs, warnings, Dask and fallback. No new public qim3d arguments.

The first delivery should expose existing Rust minimum, Gaussian, integer
histogram and six-connected labeling to Python. Add a compatible integer
Otsu estimator and bounding boxes. This unlocks a useful integration test
from raw voxels to measured objects. The [coverage review](CHUNKPROCESSING_COVERAGE.md)
lists the source locations, exact comparisons and remaining kernel gaps.
The goal is to replace image-processing calls made directly by qim3d.
Other packages can continue to use SciPy.

## Delivery order

| Priority | Deliverable | Main gap |
|---|---|---|
| P0 | Installable Python extension, threshold, batched extrema and borrowed regions | Package and bind existing kernels, especially `minimum_into`. |
| P1 | Gaussian → Otsu → strict mask → labels and boxes | Expose existing kernels, add estimator semantics and signed labels. |
| P1 | Reflected median, footprint extrema, grayscale morphology and Sobel | Add numerical variants. Current StackProcessing defaults differ. |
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
* Use PyO3 or an equivalent compiled adapter. Release the GIL around suitable
  long calls after securing owners and ruling out mutable aliases. The host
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
  until explicitly supported. Never scan an image just to establish eligibility.

### Borrowed inputs and output regions

Use one call per dense result or output box. Keep the existing maximum
signatures as convenient specializations. For local operations below,
`src` can initially be an ndarray. Add the following borrowed forms,
starting with extrema. These describe Python values passed for a single
synchronous call. Plans own coefficients and dimensions only.

```text
slabs(shape, axis, parts)                   parts = [(origin, ndarray), ...]
grid(shape, cell_shape, parts)              parts = [(origin, ndarray), ...]
plan.required_input(shape, origin, extent) -> (start, stop)
plan.workspace(shape, origin, extent)      -> tuple of (dtype, element_count)
plan.apply_into(src, origin, out, work)
```

All origins are global, coordinate tuples in array order. Dense output
starts at zero unless positioned. Extent comes from the actual output.
Use half-open, checked 64-bit coordinates. Map to `Window::dense/slabs/grid`
and a positioned `ImageViewMut`. Support uneven abutting slabs, a singleton
list, a local X-fastest table of regular cells with clipped end cells, and
origins away from zero. Add positive pitched outer strides with unit X
only after byte-reach tests. Single-owner output boxes suffice initially.
No global grid index. Reject gaps, duplicate cells, reordering and missing
diagonal neighbors before writes.

Compute required input and execution support with the same code. Expand
through each stage backwards. Only true domain edges invoke the boundary
rule. Return a conservative covering box or an empty interval for an
all-exterior transform. Declare full-axis dependencies where needed.
Local workspace queries are operation-specific. They need no global
scheduler or memory-budget API.

For Dask, qim3d will choose the output chunks, retain neighboring owners
and schedule the calls. Compare with `map_overlap`, including transfers,
queue depth and task concurrency. Preserve the existing eager `.compute()`
for Gaussian, median and extrema, lazy threshold comparison and current
OME pyramid behavior. Irregular multidimensional Dask blocks need separate
support or fallback. A halo-free per-block filter is incorrect at seams.

### Preserve existing Python calls and add minimum

The current ctypes probe takes a leading `lib`. Keep it for development.
The installed adapter should hide that argument.

```text
threshold_u16_into(src, level, out)
maximum_u16_into(src, out)
minimum_u16_into(src, out)
maximum_u16_slabs_into(shape_zyx, slabs, z_start, out)
minimum_u16_slabs_into(shape_zyx, slabs, z_start, out)
```

* Preserve `threshold(lib, x, level, out=None)` behavior for UInt16 ranks
  1–4 including empties and integer levels 0–65535. Strict greater than,
  one-byte NumPy bool destination, direct 0/1 writes at its actual address.
  Keep .NET inclusive comparison and byte masks. No Boolean marshalling,
  intermediate UInt8 volume, output scan or second pass. Test equality,
  extremes, offsets and vector tails with `threshold-u16.json`.
* Preserve `maximum(lib, volume, 3, output=out)` and the existing slab
  shorthand with `(global_z, ZYX array)` pairs. Bind `minimum_into`
  symmetrically. Start with nonempty 3D UInt16, centered side three,
  reflect, origin zero, one caller destination. No scratch. Allow a short
  last group. Then expose Rust's rank 1–4 selected-axis forms as
  `extrema_u16_into(src, kind, axes, out)`, where kind is min or max.
  A scalar size three covers every axis unless the client limits axes.
* Test `maximum.json`, positive constants for minimum, singleton dimensions,
  impulses on both sides of seams, grids with missing corners, partial X
  and uneven slabs. Verify that a full symmetric cube also matches
  `morphology.dilate/erode`. Check the actual addresses, one native call
  per group and zero calls to the old plane loop. Keep the function's
  missing-size RuntimeError and constructor's ValueError in qim3d.

## P1 segmentation workflow

Use this unchanged public example as the first cross-project acceptance
test. Run both backends on the same nonconstant UInt16 fixture containing
separated objects and a late bridge. Record actual dispatch for every
stage, including boxes. The current qim3d strict switch covers only
Threshold and maximum.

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

**Important adapter gap** — `operations.threshold` returns a Python float.
The current native Threshold branch requires an exact Python int. For a
finite, integral Python float in [0, 65535] and UInt16 input, qim3d can
pass its integer value privately after verifying NumPy equality semantics.
Keep the stored parameter unchanged. Test `level=0.0`, equality, 65535.0,
fractional values, NumPy scalars, NaN and infinities. Leave unsupported
comparisons on NumPy. No volume cast. Benchmark this step separately since
standalone NumPy threshold has often been faster.

### Gaussian smoothing

```text
gaussian_zyx_plan(dtype, sigma_zyx, radius_zyx) -> plan
gaussian_zyx_into(src, sigma_zyx, radius_zyx, out, work)
```

Bind `Gaussian::new(sigma, Some(radius), GaussianMode::ZyxReflect)`,
`workspace_len`, `apply_u16` and `apply_f32`. Require nonempty 3D
UInt16 or Float32, order zero, three active finite sigmas greater than
1e-15, nonnegative integer radii, half-sample reflection and matching
output. qim3d resolves scalar/sequence arguments, array-axis order and
default radius `floor(truncate*sigma + 0.5)` with truncate 4. Explicit
radius overrides truncate. Initially leave skipped or reordered axes,
other boundary modes, derivative orders, aliases and conversions on SciPy.

The newer upstream draft for zero-sigma identity would help with skipped
axes. Expose effective radii and workspace per active plan when available.
Preserve SciPy's tiny-sigma cutoff in the Python adapter. For an all-skipped
call the reference still fills a supplied output or returns a fresh array.
Do not forward the input object. Test sigma 0 and 1e-15 explicitly.

Full XY output groups require the clipped Z radius, two XY planes of typed
scratch and O(sum of tap lengths) immutable plan storage. Reuse plans.
Store output dtype after **each** Z, Y, X pass. Match Float64 coefficients
and accumulation, and UInt16 truncation per pass. Keep XYZ zero-exterior
round-to-even behavior available separately.

**Acceptance** — Compare intermediate planes and complete results using
`gaussian-3d.json`, `gaussian-singletons.json`, wide halos, anisotropic
sigma, explicit radius zero, radii around 10 and the review's singleton
sweep. Value 7 at sigma 2.5 gives 4 on the pinned build. Check math library,
coefficient normalization and contraction at integer boundaries per
target. Any integer mismatch blocks that route. Establish nonfinite
Float32 behavior before enabling arbitrary floating inputs.

### Counts and Otsu

```text
histogram_into(src, bins, *, step=None, origin=None)
merge_counts_into(bins, partial)
otsu_level(bins, first_value) -> int
```

Use existing typed histogram and checked merge for UInt8, Int8, UInt16
and Int16. Start with full dense data and coarseness 1. Overwrite 256 or
65,536 UInt64 bins from the type minimum (2 or 512 KiB per worker).
Exclude halos. For stepped reads, sample on the global lattice anchored
at zero, matching `volume[::sz, ::sy, ::sx]` without a contiguous copy.
Preserve partial final blocks. Check overflow before mutating counts.

Return the **intensity** of the first maximizing split, including its
signed offset. Trim outer empty bins, retain interior gaps and match the
pinned scikit-image count precision, cumulative sums and tie breaking.
Budget O(bins) work. Current Rust midpoint Otsu returns 5 for [0,0,0,10],
where qim3d returns 0.0. Preserve constant-image ValueError, coarseness
validation, warning behavior and float conversion in Python. Test signed
extremes, sparse gaps, ties, high counts beyond exact Float32 integers,
empty partials and changing chunk splits against `tests/operations`.

### Components and boxes

```text
label_workspace_len(shape_zyx, connectivity) -> int
label_into(src, connectivity, labels, parents) -> count
boxes_into(labels, max_label, starts, stops, present)
```

Start with dense or borrowed full-domain 3D bool/UInt8, nonzero foreground,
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
cost. A streaming implementation needs cross-face equivalences, deterministic
relabeling and replay or spill before final emission.

## P1 · Local filters and morphology

### Median and footprints

```text
median_plan(dtype, size, footprint, origin, mode, cval) -> plan
grey_plan(kind, dtype, footprint, origin, mode, cval) -> plan
```

Use the shared region and workspace methods. Start with 3D UInt8, UInt16
and Int32, same dtype, default origin zero and reflect. Accept one of
a size tuple or Boolean footprint for median. Begin with sides **2 and 3**.
For width n, sample offsets `j - floor(n/2) - origin` for j in [0,n).
Select sorted index floor(active_count/2), including even counts. Preserve
repeated edge votes. One typed scratch sample per active footprint entry
per worker plus bounded row metadata. The existing `filters::median_into`
and C plane bindings implement odd cubes with zero exterior. Reuse that
path only for matching constant zero requests. The C radius limit 31
is a binding limit. Float total ordering is a different contract from
SciPy special-value behavior.

For grayscale operations support erosion, dilation, opening, closing,
white and black top hats. Add Boolean extrema for `make_hollow`, then
asymmetric footprints, even widths, origins and additional modes. Match
SciPy's dilation reversal and even-origin shift. Propagate both pass
supports and apply physical boundaries at each stage. Use bounded rolling
intermediate planes, preserve subtraction dtype and keep the original
until its last use. StackProcessing's directional binary approximation
must remain separate.

**Acceptance** — A positive singleton 7 stays 7 under reflected median.
For C-order 1…8 in 2³, size 2 gives 5 at the far corner. Test asymmetric
impulses, larger-than-image footprints, guards, missing coverage and
`output=` identity. Check all six `tests/morphology` families.
`filters.tophat` computes input minus scikit-image white top hat with a
Euclidean ball, radius 3 by default, optionally inverting before and
after for bright backgrounds. Check this expression separately from
`morphology.white_tophat`, including Boolean subtraction errors.
`remove_background` defaults to median side 2 followed by this ball path.

### Sobel magnitude

```text
sobel_magnitude_into(src, out, work)
```

Start with Float32 rank 2 and 3. Use reflected boundaries, derivative
[-1,0,1] along each axis and unnormalized [1,2,1] smoothing on the others
in SciPy pass order. Reproduce the typed directional results before
squaring, summing in axis order and applying NumPy sqrt. Use radius-one
support and bounded line/plane scratch. Test ramps in each axis, borders,
constant and signed data, overflow and degenerate dimensions. The current
Rust magnitude gives 2 at the center of the 3D unit ramp versus 32 in
qim3d. A global multiplier cannot fix boundaries or typed arithmetic.

Add integers only after testing wraparound before sqrt and actual output
promotion (UInt8 → Float16, UInt16 → Float32 on this build). Keep the
existing rank-specific axis rule and the separate `dask=True` behavior,
including its failing NumPy conversion branch, with qim3d.

## P2 · Geometry and resampling

```text
zoom_plan(input_shape, output_shape, dtype, order, mode, cval, grid_mode) -> plan
affine_plan(input_shape, output_shape, dtype, matrix, offset, order, mode, cval) -> plan
sample_into(src, coords, order, mode, cval, out)
```

Cover 2D and 3D UInt8, UInt16, Float32 and Float64 first. Orders 0 and
1, matching output dtype, nearest, constant and grid-constant boundaries.
Use Float64 coordinates in array order. Coordinates for an arbitrary
output box can be individual arrays or a leading coordinate axis.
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
  allow bounded coordinate tiles from qim3d first. A 3D Float64 coordinate
  field alone costs 24N bytes. Query mapped support per box, including
  interpolation neighbors, and validate coverage before writing. No dense
  coordinate volume for zoom or affine. Orders 2–5 need a separate spline
  prefilter and boundary contract with full-line dependencies.

## P2 · Reductions, derivatives and tensor analysis

```text
threshold_from_counts(method, counts, centers) -> float
threshold_samples(method, src, step, work) -> float
positive_stats(src, mask=None) -> (count, mean, centered_sum)
gaussian_axis_plan(dtype, axis, sigma, radius, order, mode) -> plan
tensor_plan(dtype, sigma, rho, full) -> plan
tensor.apply_into(src, origin, values, vectors, work)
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
  axes and typed intermediates. Reuse plans across slabs. Pin correlation
  direction with an impulse and signed ramp. The current zero-exterior
  StackProcessing axis passes and finite differences are distinct.
* For 3D structure tensors use the pinned structure-tensor 0.3.4 path.
  Compute X, Y, Z Gaussian derivatives at sigma, then smooth the six
  products at rho, nearest boundaries at each stage, truncate 4. Defaults
  are 1 and 6. Keep the StackProcessing zero-exterior plan available.
  Per-axis source support grows by both radii.
* The six tensor components are private. Let Rust choose their order and
  layout for simplicity, throughput and peak memory. Prefer constructing
  and diagonalizing the tensor in one native call per output group, writing
  eigenpairs directly into the final destinations. Bound intermediates to
  the group plus required halos and publish typed workspace counts. If
  separate stages need different component orders, remap references or
  indices without copying pixels. Check that the smallest-vector path
  avoids allocating a full-volume basis or six full-volume tensor fields.
* qim3d owns the conversion of nonfloating input to Float32, optional
  seed-0 uniform noise in [0, 1e-10) and resulting Float64 promotion.
  Preserve the global random sequence across partitions. Until verified,
  keep perturbed inputs on the reference path. Write ascending eigenvalues
  (3,Z,Y,X), smallest vector (3,Z,Y,X) or full basis (3,3,Z,Y,X). Permit
  separate output component views. Test constant inputs, noise on/off,
  anisotropic ramps, near-ties and the original basis axis order. Check
  eigen-equations and projectors for diagnostics. Public sign, ordering,
  degeneracy and NaN behavior must also agree before dispatch.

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
  single-voxel, diagonal and long-range nearest sites across splits.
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
| `spheres_into(rows_zyxr, origin, out)` | Write the union of closed spheres into a 3D Boolean box using clipped bounds and global coordinates. No per-sphere index volume. | Compare every voxel for fractional radii, tangency, clipped spheres and overlaps. |
| `profile_into(image, src_yx, dst_yx, out)` | Match scikit-image profile_line on 2D and trailing channels, linewidth 1, reflected interpolation, inclusive endpoints and default type-dependent order. Use line-sized storage. | Compare sample count, dtype, reversed and oblique lines and excursions outside. |
| `lab_to_rgb_into(lab, rgb)` | Optional small Float64 triples with scikit-image defaults, clipping and warnings. Constant scratch. May instead remain a visualization dependency. | Verify existing segmentation palettes, gamut extremes and neutral colors. |
| `overlay_u8_into(background, foreground, alpha, hide_black, out)` | Optional optimization for packed H×W×3 after qim3d normalization. Skip black when requested, clip then truncate. Avoid per-pixel Python and mask expansion. Keep independent .NET component planes. | Verify zero and unit alpha, channel order, black pixels and rounding against `overlay_rgb_images`. |

For full compatibility also inventory the remaining accepted SciPy
keywords, modes, dtype conversions, 2D and 4D use, legal aliasing, metadata,
strided arrays and unusual inputs against each supported dependency build.
Expand one proven combination at a time. Keep `convolve_plane_into` for
private tests. A future `correlate_f32_slabs_into(shape, slabs, z_start,
weights, out)` can reuse `convolve_into` with odd Float32 taps in supplied
order, zero exterior, half-width support and no pixel scratch. Verify
[10,20,30] with taps [1,2,3] gives [80,140,80]. There is no current
public general convolution, FFT or registration requirement in qim3d.

## Acceptance for every delivery

1. Specify the exact subset, reference version, output dtype, errors,
   required region, number of passes and peak workspace **before** code.
   Add a failing shared fixture first. Include non-cubic, singleton, empty,
   constant, extreme, seam, last short block, invalid and alias cases.
2. Require exact integers, masks, canonical bytes, label IDs and threshold
   selections. For finite Float32 Gaussian and normalized Float32
   correlation use absolute error ≤ 1e-6 + 1e-6 × |reference|, as in the
   upstream fixtures. For other floating kernels start with the upstream
   CPU comparison budgets of 1e-5 absolute plus relative for Float32 and
   1e-10 each for Float64 on well-scaled fixtures. Tighten or justify
   per operation before implementation. Check NaN locations, infinities,
   signed zero and downstream discrete choices separately.
3. Prove Python dispatch, fallback before writes, guard preservation,
   actual pointers, output identity, no retries after partial failure and
   input immutability. Vary source splits independently of destination
   splits. Include missing diagonal cells, oversized radius, cancellation,
   disjoint workers, singleton lists and growing depth at fixed group size.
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
