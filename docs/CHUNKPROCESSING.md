# Experimental filter backend contract

## Development contract for the next release

Target the ChunkProcessing development build (`0.2.0.dev1`).
Require `getattr(package, "API_REVISION", 0) >= 11` for the
Python numerical contract. Use `package.open_backend(path)` to select the
library. ChunkProcessing checks the ABI, minimum native revision and
required exports once per cached selection. It owns path resolution and
the bundled library. Keep storage selection independent.

Keep the public SciPy `mode` names. Pass `boundary=` to native filters
and sampling. Translate filter `wrap` and `grid-wrap` to `periodic`,
including per-axis sequences. Sampling keeps its own boundary rules.

`original` bypasses discovery. Before execution, `auto` falls back when
the package is missing, too old or raises `BackendUnavailableError` on
open. In `require` mode, report the incompatible Python revision or
preserve the loader's diagnostic and exception chain. Never retry a
failed computation, even if it raises the same exception as a failed open.

### Whole-array Python migration

See the [development verification](CHUNKPROCESSING_WHEEL.md#v020-development-verification).
Use the backend returned by `open_backend(path)`. Keep `threshold_into`,
`minimum_into`, `maximum_into` and `correlate_into` on complete arrays.
Select `gaussian_zyx_into` explicitly for smoothing and the supported
first partials, retaining reflection, radius, axis order and floating
smoothing policy. Higher derivatives still use `gaussian_derivative_into`.
The new direct stencils and zero-exterior tensor operation have different
contracts. Keep the existing smoothed analysis, reflected Sobel and
unsigned distance transform. Volume stretching resamples coordinates
and does not use the Rust intensity stretch.

The [v0.2.0 argument order](https://github.com/sporring/ChunkProcessing/blob/2a69c82ce9ac45e8e955796265f269d496dfb0e8/spec/operations/argument-order.md)
puts workspace before the destination inside Rust. The Python binding
continues to accept `median_into(src, radius, out, scratch=work)`,
`label_into(src, connectivity, labels, parents)`, `edt_into(mask, distances, work)`
and `plan.forward_into(src, dst, work)`. Test median and distance with
equal-length scratch and result buffers. Check the entire destination
against the reference and the guard elements around both buffers.

Require one native threshold call on empty, singleton and thick inputs,
including ties. Check caller-owned output identity, unchanged guard bytes
and overlap rejection. Check reflected Gaussian edges, Int32 unit weights
above 2²⁴ and the corrected packed erosion anchor and opening/closing at
a word boundary. Keep explicit windows outside qim3d. Test missing and
incomplete libraries via public selection before any output write.

Keep `filters.Threshold(level)(a)` on `threshold_into` with a final NumPy
Boolean destination. The private whole-array experiment
`_chunkprocessing.threshold_packed(a, level, *, out=None)` accepts positive
rank 1–4 dense native UInt16 arrays, the same integral levels as the
public filter and an optional caller-owned `PackedMask`. Return that exact
destination or allocate one with `PackedMask.empty(a.shape)`. Use a single
`threshold_packed_into` call with strict greater-than. Never allocate a
dense mask en route. Each row has ceil(X/64) native UInt64 words, low X
first, with zero padding. Validate disjoint writable storage and logical
shape before writing. Decline unsupported calls before dispatch. Consumers
can retain the result for packed logic and counting. Unpack only at an
explicit boundary. Directional packed morphology differs from qim3d's
footprints and stays outside existing filters.

### Packed two-level validation

Use the private `_chunkprocessing.has_at_most_two_values(a)` in
`segmentation.watershed` and `processing.local_thickness`. Both accept
arbitrary pairs of intensities as binary, including two nonzero values.
Preserve the input to the downstream algorithm, the watershed error on
three values, and the Otsu branch in local thickness. Boolean arrays pass
without a scan. Keep the NumPy unique-value check for other layouts and
types, empty arrays, original mode and unavailable automatic dispatch.

For plain dense native UInt16 images and volumes use one packed buffer.
Write `a > min(a)`, count, overwrite with `a > max(a) - 1` and count
again. The second set is a subset of the first for nonconstant inputs.
Equal counts exclude every value strictly between the extrema. Constant
and consecutive extrema need no predicates. This global reduction can
borrow a flat view, using exactly `8 * ceil(a.size / 64)` payload bytes.
No dense mask, unpacking, sorting or image copy. In auto mode retain
NumPy below 8192 samples to avoid call overhead. Require mode exercises
the eligible path at all sizes. Select a single backend before starting.
Propagate native errors and reject unexpected destinations without retry.

Check read-only inputs, extrema and ties, partial words, storage reuse,
third values at the tail, unsupported views, backend selection, and both
consumers against their original results. Check that callers reusing
packed morphology buffers cannot bypass tail validation between calls.

### Other development interfaces

Rust owns `View`, `ViewMut`, `PlaneView`, `Histogram`, convolution planning
and SIMD selection. The Python whole-array correlation contract remains
`backend.correlate_into(src, weights, out)` with stored kernel order, zero
exterior and no flips. Test an asymmetric kernel, odd row widths, caller
pointers, poisoned padding, exact counts, Boolean output, stale adapters
and post-dispatch errors. Use the existing numerical tolerances for SIMD.
No platform-specific tuning or Python-side view descriptors are required.

Start with the [developer installation and test instructions](CHUNKPROCESSING_WHEEL.md).
Call `backend = chunkprocessing.open_backend(path)`. For the historical
signatures below, read `operation(lib, src, ...)` as
`backend.operation(src, ...)`, including plans and workspace queries.
Only ABI instrumentation accesses the private numerical library handle.
See [optional TIFF I/O](CHUNKPROCESSING_TIFF.md) and [local HDF5 and Zarr](CHUNKPROCESSING_STORAGE.md) for the independent storage bindings.

### Historical experiment pins

The initial trial used qim3d `d2d9cc0` and ChunkProcessing `0fffbca`.
See the [tested builds](CHUNKPROCESSING_RESULTS.md).
See the [binding requests](CHUNKPROCESSING_REQUIREMENTS.md) for numerical gaps
and the [coverage review](CHUNKPROCESSING_COVERAGE.md) for the broader
inventory at an earlier pin.

Use the adapter and library from the same pin. ABI v1 alone does not
identify the scalar bindings. Earlier benchmarks refer to older releases.

The [FFT assessment and translation benchmarks](CHUNKPROCESSING_FFT.md)
use a newer matched pair at `14dcd12`. The same selector controls
`qim3d.processing.estimate_translation`. Its reference implementation uses
NumPy.
The [batched solver checks](CHUNKPROCESSING_RESULTS.md#batched-symmetric-eigensystems)
use `a6a1ef9`. The [Gaussian policy checks](CHUNKPROCESSING_REMAINING.md#whole-array-integration)
use `cf0ed66`, including [64-bit pixels](#exact-int64-and-uint64-pixels).

## Whole-array buffer extensions

For issues #4–6, tested qim3d `a7a4201` plus this change against ChunkProcessing
`ee442cf` with `spec/operations/qim3d-buffers.md`. The array revision is
still 2. Require the matched entry points before dispatch, reject mismatches
and never retry a failed native write.
These additions apply in auto and require. Original remains the control.

* For matching 8/16/32-bit integer YX or ZYX Gaussian derivatives call
  `gaussian_derivative_into(lib, src, sigma, out, order=..., axes=...,
  radius=..., boundary=..., cval=...)`. Preserve pass order, orders 0–6, zero
  scale skips, finite padding and all five modes. Keep signed Float64
  intermediates and round once to nearest even with saturation. The
  binding queries `gaussian_derivative_workspace_bytes` and allocates
  rolling scratch. Verify its byte bound, both signs, exact ties, mixed
  orders and identity of caller buffers. Smoothing keeps its typed passes.
* Request `policy="propagate"` for matching Float32/64 flat rank filters
  and flat grey plans, including fast paths. For matching floating
  smoothing request `policy="auto"` on `cf0ed66` so ChunkProcessing
  handles nonfinite data, negative zero and unsafe Float64 pair sums. See the
  [policy measurements](CHUNKPROCESSING_RESULTS.md#gaussian-propagation).
  Active NaNs propagate regardless of sign. Excluded votes and zero-weight
  taps do not contribute. Rank −0 before +0. Smooth opposing infinities
  to NaN and preserve a constant, including −0 and finite extrema.
  Check classes and signs exactly and use the finite tolerances below.
  Derivatives, Sobel, non-flat heights and sampling retain separate checks.
* Only sampling accepts additional layouts. Use
  `backend.validate_sampling_source(src)` to check positive-stride NumPy
  channels, stepped crops, transposes and Fortran arrays before reading
  values. Pass the original array to `sample_into` or the sampling plan's
  `apply_into`. Preserve existing rank, order, dtype and boundary limits.
  Check exact agreement with dense sampling, original pointers and
  unchanged backing storage. Allocate final dense channel planes once
  for ZYXC slicing and return the existing channel-last view.
* Issue 9 covers filter inputs, writable strided destinations and reversed
  axes. Keep these on the reference path in auto and refuse in require.
  Never copy an input just to enable dispatch. No public signature changes.

## Python-side migration contract

On qim3d `57b0133` with ChunkProcessing `a555dd2`, keep all public
signatures and the three backend modes. The following rules supersede
the historical compatibility choices below.

* In `auto` and `require` with revision 2 use widened integer Sobel
  and non-flat morphology. Preserve output types. Check against widened
  arithmetic on random data and both signs of extreme steps. Remove
  the directional SciPy probe. Older bindings without widened Sobel
  defer integer Sobel to the reference in auto. Keep `original` for
  explicit comparisons, including overflow and floating error handling.
* Normalize NumPy integer axes, sizes, origins, orders and radii to
  Python integers. Map filter-only grid-mirror, grid-wrap and
  grid-constant to reflect, wrap and constant. Do not change geometric
  interpolation modes. Interpret real numeric footprint entries by
  nonzero membership, converting only the kernel. Preserve public errors
  for duplicate axes, incompatible lengths, invalid origins and output
  shapes. Supplying size and footprint warns and uses the footprint.
* In auto, return a final typed copy for zero Gaussian scales and a
  correctly shaped empty result for a zoom that rounds down to zero.
  Avoid native setup and reference imports for these cases. Require
  continues to demand a real kernel. Do not write to read-only or
  partially overlapping outputs on an unvalidated path.
* For `sobel(vol, dask=True)` use dask-image's overlapping directional
  filters, combine before computing and return a NumPy array. Preserve
  the Dask reference arithmetic and test both input kinds at internal
  and physical boundaries. Use zero normalized position for a singleton
  warp axis. For channel-last random slices use only the three spatial
  extents to choose a common plane. Earlier adapters defer interleaved
  channels to the reference sampler.
* Exercise public native workloads under a pytest guard on direct
  SciPy imports from qim3d. Allow test or third-party imports. Keep
  reference-only and no-library tests separate.

## Numerical decisions

For new kernels, prioritize accuracy against an independent mathematical
reference and consistent results across platforms. Preserve public
parameters, requested boundary conditions, dtype and output ownership.
Treat SciPy comparisons as evidence. Traversal-dependent NaN behavior,
intermediate integer wraparound and platform-specific overflow are
insufficient reasons to add compatibility modes.

The [remaining Section 1 requests](CHUNKPROCESSING_REMAINING.md)
describe how to test the remaining numerical cases. The sections below
describe current dispatch. Changing a result convention requires explicit
fixtures and documentation of the impact on existing scripts.

## Selection and failure policy

Keep [the existing entry points](../qim3d/filters/_common_filter_methods.py).
Threshold, neighborhood filters, Gaussian, Sobel, the background filter
and all six `qim3d.morphology` operations participate. The same selection
controls segmentation primitives and spatial resampling. Structure tensor
is an explicit experiment in require mode only. Classes and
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
first. Keep debug logging for native hits and auto fallback reasons.
Discover a matching numerical wheel lazily. Let the package resolve its
bundled library unless `CHUNKPROCESSING_LIB` is set. That explicit path
takes precedence even when invalid. For overrides prefer the development
adapter if supplied on the Python path, otherwise use the installed
adapter's `open_backend(path)`. Treat a missing or insufficient public
revision or a `BackendUnavailableError` during selection as unavailable
before allocating a result. Treat a plan constructor's ValueError as an
unsupported argument before handing over
image storage. Propagate allocation and execution exceptions,
including native status errors. A failed operation may have written part of
a supplied output. Discard it. Never retry. Verify actual ABI entry in tests
and benchmarks, since even a successful numerical comparison can hide fallback.

Import SciPy only on the reference path. Keep Dask and scikit-image
imports inside the calls that use them. A fresh process must be able to
import filters and morphology and execute compatible calls with SciPy
blocked. Other qim3d modules and fallback paths still need SciPy.

## Whole-array revision 2

These additions extend the earlier subsets below. Require a matched
adapter with `ARRAY_FILTER_REVISION >= 2` before allocating or handing off
an image. Preserve the existing signatures, validation, fallback rules
and dense YX/ZYX layout. The binding selects the scalar specialization.
Integer sources here are signed and unsigned 8, 16 and 32 bits.

* `minimum`, `maximum`, `median` and their classes use
  `grey_plan` or `median_plan` and `apply_into(src, out)` for integer
  to Float32/64 requests. Select in source precision and convert once.
  Allow one mode per selected axis for rectangular extrema in axes order.
  Keep sparse mode sequences on the reference path. Require exact selection
  and conversion. Scratch is zero for direct extrema, up to six longest
  lines for sliding rectangles or a vote list for general median.
* `gaussian` and `Gaussian` allow all six integer sources with floating
  output for smoothing and sampled derivatives. Use `gaussian_derivative_into`
  for mixed partials including first order, with axes, mode, cval, radius
  and order unchanged. Accept orders through six per axis. Skip zero scales.
  Retain floating stores between passes and one typed line. Matching integer
  destinations require the later buffer extensions. Use the normalized tolerances below,
  scaling absolute error by max(1, product of derivative kernel L1 norms)
  for small scales.
* Enable integer splines on the same calls as floating splines below.
  Use one Float64 coefficient field, round ties away from zero and saturate
  once. Check exact knots, overshoot, constant and nearest borders.
* Allow YX watershed markers, label boxes and distances with the existing
  label, boxes and EDT calls. Use 4/8 connectivity, two half-open bounds
  per object, and the virtual site (−1, 0) for all foreground. Keep the
  public ConnectedComponents volume rank check. Test gaps, compact labels,
  singleton axes and distances against enumeration.
* In `auto` and `require` with this revision, select
  `sobel_magnitude_into(..., directional="wide")` for integer Sobel and
  `grey_plan(..., arithmetic="wide")` for integer non-flat morphology.
  Use signed Int64 directions, exact UInt128 sum of squares and a Float64
  root with one final cast. For morphology keep signed Int64 intermediates
  through both passes and saturate only the final value. Check opposite
  steps, extreme votes, compound operations and output identity. Use no
  directional images and only bounded morphology rows. Without the library,
  auto can return the original overflow-prone results.

Verify single native calls and borrowed storage, rejected stale adapters and
failed requests before accepting timings relative to original qim3d.

## Matched extensions at 68b8f10

Use public bound methods for these operations. The older explicit-handle
selection and symbol checks have been retired.

* Use `shear_plan(lib, shape, dtype, shifts_zyx, order, "nearest")`
  for 3D nearest and linear shear with integer shift magnitudes ≤ 2⁵².
  Preserve the original X,Y,Z addition order and linspace endpoints.
  One output and constant scratch replace the three coordinate fields.
  For arbitrary linear nearest-exterior coordinates, borrow them unchanged.
  Require the UInt16 [5.1, 4.5, −0.6] regression to return 27735.
* For Float32/64 images, use `prefilter=True` with orders 2–5 on
  zoom_plan, sample_into and compatible rotation plans. Require the
  original prefilter, same output type and finite inputs with room for
  intermediate values. One Float64 coefficient field takes 8 × product
  of the input lengths in bytes for constant mode. Add 24 to each real
  length before multiplying for nearest or grid-constant. Avoid a padded
  source copy. Integer splines require revision 2. Test singleton
  axes, edge extension, maps, stretch, dtype and workspace. Measure
  full public calls before choosing the automatic subset. The measured
  cubic warps support automatic selection. Higher-order rotation stays
  on the reference path in 3D because SciPy filters one plane at a time.
  The public blob rotation already specifies linear interpolation.
* Keep the optimized first partial. For other positive derivative orders
  use `gaussian_derivative_into(lib, src, sigma, out, order=..., axes=...,
  radius=..., boundary=..., cval=...)` on matching Float32/64 images.
  Allow orders 0–5 per selected axis, any requested pass order, all five
  Gaussian modes and skipped sigmas. Use a single typed scratch line.
  Compare normalized derivatives and splines at absolute and relative
  tolerances 2e−5 for Float32 and 1e−10 for Float64.
* For all six grayscale morphology operations, pass `structure` to
  `grey_plan` with the original 3D footprint or matching dense kernel.
  For this older release keep increasing axes, origin, exterior votes
  and typed stores per pass.
  Accept finite heights with safe intermediates. Exclude Boolean, UInt32,
  fractional heights on integer images and potentially overflowing votes.
  Preserve exact integers, floating tolerances above, output identity and
  disjoint storage. Test asymmetric supports and compound operations.
  Two-pass plans use the binding's bounded row cache.
* The earlier NumPy eligibility reductions remain in use for this
  older release. Current floating smoothing delegates the bounds scan
  to the binding. Neither path requires an image-sized mask.

## Whole-volume segmentation and sampling

These base contracts also apply to the earlier spatial release `988ba24`. Apply the selection table
above to the following private calls in `qim3d._spatial`. Keep public
signatures and defaults unchanged. Borrow nonempty native aligned dense
C-order NumPy arrays for one synchronous call, including read-only input.
Keep the final result in qim3d. Allow Boolean, 8/16/32-bit signed and
unsigned integers and Float32/64. For 64-bit integer inputs use the
[operation-specific subset](#exact-int64-and-uint64-pixels). Leave other layouts and types to the
reference path. No new streaming or overlap protocol.

* `label(src, connectivity=...)` replaces ndimage.label for 3D watershed
  markers (default 1) and connected_components (explicit 1/2/3). Map
  directly to 6/18/26 neighbors. Require exact compact nonzero labels in
  scan order and count, including NaN foreground. Call
  `label_into(lib, src, connectivity, labels, parents)` with Int32 below
  2³¹ − 2 elements and Intp otherwise. Allocate label_workspace_len
  unsigned parent entries of matching width (ceil(N/2)+1).
* `boxes(labels, index)` uses `boxes_into(lib, labels, n, starts, stops,
  present)` on 3D Int32/Intp labels. Recompute the maximum for all boxes
  because labels are mutable. Allocate two (n, 3) Intp tables and n
  Boolean flags. Return exclusive-stop slices, None for gaps or a
  singleton list for one present index. Preserve empty lists and index
  validation. Avoid full-image conversions for one component.
* `distance_transform_edt(mask)` calls `edt_into(lib, mask, distances)`
  for exact Float64 unit distances on a 3D grid with three longest-axis
  lines of work. All foreground uses the virtual site (−1, 0, 0).
  Keep peak selection, flooding, validation and counting in qim3d/skimage.
* `zoom(input, zoom, order, ...)` rounds each scaled length to nearest
  even and calls `zoom_plan(lib, shape, output_shape, dtype, order, mode,
  0, grid_mode)`. Use endpoint/constant sampling or grid-constant for
  existing OME-Zarr blocks. Do not compute lazy arrays or change scheduling.
  Stretch uses explicit target dimensions and nearest exterior if the
  endpoint arithmetic agrees. Rotate generated blobs with
  `rotate_plan(lib, shape, dtype, angle, axes, order=1)` and expansion.
  Use `shear_plan` for nearest and linear shears. Apply each plan
  once into an empty same-type destination, without coordinate fields.
* `map_coordinates(input, coordinates, order, mode)` uses
  `sample_into(lib, input, coordinates, order, mode, 0, out)` for arbitrary
  warps and slices. Borrow finite Float64 coordinates with one field
  per axis. Preserve existing formulas and axis order. Sampling requires
  finite 2D/3D scalar data, positive sizes, order 0 or 1 (Boolean only
  order 0) or the spline subsets above. Use positive-stride source views on the new matched binding.
  Keep unsupported storage on SciPy. Compare complete integer results exactly, floating
  samples with absolute and relative tolerances 2e−6 / 2e−12 for
  Float32 / Float64. Test exterior samples and half ties explicitly.

For stretch, generate explicit coordinates if the last zoom coordinate
differs from linspace. Use the exact shear plan for eligible shifts.
Borrow coordinates without adjusting exterior values. The native sampler
handles the [rounding counterexample](CHUNKPROCESSING_REQUIREMENTS.md).

The three coordinate fields cost 24 bytes per output voxel. A rectangular
slice only builds the selected plane. OME-Zarr supplies dtype and empty
metadata to Dask to prevent synthetic native calls during graph creation.

### Spatial release filter additions

Allow selected axes on grey_plan and median_plan. Preserve the
SciPy 1.18.1 expansion rules. Separable extrema interpret sizes in
selected order. Median and sparse footprints keep array order. Their
origins follow selected order only when axes are omitted. Keep incompatible morphology
footprints and duplicate axes on SciPy. For Gaussian, pass selected
axes in requested order, scalar or per-axis modes, sigma, radius and
optional order to the appropriate Gaussian binding. The fast first partial requires
matching Float32/64, increasing axes and reflect or nearest. Use the
sampled derivative for this public contract. Test one output only and
normalized-image agreement within 2e−5 / 1e−10 absolute and relative.
Automatic UInt8/16 to Float32/64 smoothing is enabled on this release. One line of work suffices for ordered passes,
with the existing plane bound for scalar-mode partials. Test destination
identity, strict dispatch, failures without retry and reference fallback.

## Exact Int64 and UInt64 pixels

Use the public whole-array methods for the following operations. Keep
scalar selection in ChunkProcessing. In auto mode use the reference for
unsupported combinations. Require mode must reject these before execution.
Preserve execution errors without retry.

| qim3d operation | Public backend method | Supported subset |
|---|---|---|
| `filters.Threshold(level)` | `threshold_into(src, level, mask)` | Rank 1–4 including empty. Strict greater than an in-range Python or NumPy integer. Exclude Boolean and floating levels. Write canonical Boolean bytes. |
| `filters.minimum`, `maximum` and corresponding classes | `minimum_into(src, out)`, `maximum_into(src, out)` | Centered scalar size 3, reflect, all axes, no footprint. No image scratch. |
| `filters.median` and class | `median_into(src, radius, out, boundary=...)` | Existing centered odd scalar fast path (1–63), reflect or constant zero where no logical axis is singleton. One typed neighborhood of scratch over nonsingleton axes. |
| Labeling and EDT | `label_into(src, connectivity, labels, parents)`, `edt_into(src, distances)` | Read nonzero directly, including negative values. Unchanged label capacity, parent workspace and Float64 distances with line scratch. |
| Slicing and coordinate warps | `sample_into(src, coords, order, mode, 0, out)` | Finite Float64 coordinates with output rank 1–3. Orders 0 and 1, constant zero or nearest exterior. No prefilter or converted source. |

Use dense native YX or ZYX inputs except where noted. Keep matching
destinations for selection and sampling, including disjoint supplied
filter outputs. Preserve the existing coordinate construction for shear
and stretch. Direct zoom, rotation and affine plans, spline interpolation,
general neighborhood plans, mixed output, morphology, Gaussian and Sobel
remain outside this release's 64-bit input contract. Pair comparisons
stay in NumPy. Sparse histogram replay has no corresponding qim3d call.

Check exact integer ordering at the endpoints and above 2⁵³, since
SciPy can lose low bits. Nearest selects the higher index at a half.
Linear interpolation uses the exact binary coordinates and rounds once
with half ties away from zero. Test both signed and unsigned sources,
integer knots, clamping, outside zeros, one-ULP neighbors of half ties,
compact labels, read-only source pointers, destination identity, old
bindings and unsupported requests. Recheck the public regression subset
in both modes while recording direct SciPy imports.

## Operation contracts

Borrow exact NumPy ndarrays in native-endian, aligned, C-contiguous
storage. Accept read-only inputs. Preserve logical shape including singleton
axes. Exclude negative strides, subclasses (including memmap), swapped bytes,
unaligned data and, outside sampling, strided slices, transposes and
F-only arrays. Keep dtype
metadata on the reference path. A post-integration probe showed that
SciPy 1.18.1 drops custom UInt16 dtype metadata on a new maximum result
while an allocation using the source dtype retains it. This narrows the plain-array
subset to preserve observable behavior. A positive offset
into valid contiguous storage is fine. Never coerce, transpose or repack.
The caller guarantees valid backing storage, no concurrent mutation and
exclusive output access for the synchronous call. Retain owners until return.
Rust receives active lengths and keeps no pointers. No internal worker pool.

### Whole-array selection

The general paths below support signed and unsigned 8, 16 and 32 bits.
See the [64-bit subset](#exact-int64-and-uint64-pixels) for exact integer selection.
ChunkProcessing selects each compiled specialization. Call the bound
equivalents of its generic Python functions below.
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
  positive integer size, or one nonempty Boolean or real numeric footprint
  of matching rank, use `median_plan(lib, dtype, ...)` or
  `grey_plan(lib, kind, dtype, ...)` then `plan.apply_into(src, out)`.
  Plans take `size`, `footprint`, integer `origin`, `mode` and `cval`.
  Rebuild offsets from the current footprint each call. Check anchor
  floor(size/2) + origin inside each axis. Even medians take the upper
  middle vote. Include exterior votes on real singleton axes. Preserve
  the warning for simultaneous size and footprint in qim3d.
  Keep direct centered size-three extrema and odd median fast paths
  where equivalent. Explicitly request reflection despite the standalone
  median's faster zero default. Single sparse extrema have no pixel scratch.
  Median needs one typed sample per vote. General plans use O(votes)
  metadata. Large dense boxes use a constant-size descriptor.
* `qim3d.morphology.{dilate,erode,opening,closing,white_tophat,black_tophat}`
  keep `(volume, kernel, method="scipy.ndimage", **kwargs)`, existing
  conversion and 3D validation. The historical method name selects the
  same footprint and boundary semantics under all backends. Use `grey_plan` with the corresponding
  operation, including dilation's reversed offsets. For non-flat integers on revision 2,
  widen top-hat subtraction before clipping. Boolean hats use XOR with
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
  tolerances of 1e-5 (Float32) or 1e-10 (Float64). Integer promotion is specified below.
* `gaussian(volume, sigma, dask=False, chunks="auto", **kwargs)` and
  `Gaussian` use `backend.gaussian_zyx_into(src, sigma, out, radius=radius, boundary=boundary, cval=cval)`
  for integer and supported floating images. Accept scalars or one Python
  number per selected axis, finite nonnegative sigma and optional
  explicit integer radii. For custom
  truncation compute floor(truncate × sigma + 0.5) on active axes.
  Explicit radius takes precedence. Preserve the requested pass order. Set unselected sigmas to zero.
  Skip axes at sigma ≤ 1e-15, preserve fresh output for identity and
  store the output dtype after each active pass. Default
  radius is floor(4 × sigma + 0.5). By default use ZYX passes with
  Float64 fused multiply-add at every radius. Check native fixtures
  exactly, preferring their `fused` values. For comparisons with SciPy
  allow one intensity level per active filtering pass, zero relative
  tolerance. A normalized smoothing pass does not amplify existing
  error, but truncation can introduce another one-level difference.
  This is a test budget for integer Gaussian only. Preserve exact
  identities, boundaries, masks and rank statistics. A downstream
  threshold can change a decision near its cutoff. Same-type ZYX smoothing uses at most two
  XY planes plus taps. Ordered line passes use one longest-axis line. The numerical evidence is specific to the
  [tested build](CHUNKPROCESSING_RESULTS.md).

Spatial filters require nonempty 2D or 3D inputs (3D for morphology and
background estimation), Dask off and half-sample reflection by default.
Neighborhoods, grayscale morphology and Gaussian support reflect, nearest,
mirror, wrap and constant. Use finite representable constants, integral
for integer rank filters. Allow `output=None`, a supported dtype specification or a writable,
disjoint ndarray with the same shape, a supported dtype and dense storage.
Return it by identity. Fall back in auto for overlapping buffers,
unsupported modes, footprints and conversions. Eligible filters reject
unknown keywords with TypeError before loading the library.
Keep Boolean results canonical, including logical true from noncanonical
input bytes. No repacking or halo copies.

### Planar dispatch

Pass whole YX images and destinations directly. Keep (1,Y,X) volumes
three-dimensional. Gaussian scales, radii, axes and sampling coordinates
follow array order. Always request the qim3d boundary, including explicit
reflection when the binding defaults to zero. Two active Gaussian axes
need at most one plane of pixel scratch. Preserve reflected, unnormalized
`sobel_magnitude_into` for qim3d. A unit ramp has interior magnitude 8
in YX and 32 in ZYX.

Use the existing rank-aware `label_into`, `boxes_into`, `edt_into` and
`sample_into` in the spatial adapter. The private phase correlation accepts
`fft_plan((h, w), real=True)` with a packed (h,w//2+1) spectrum. Preserve
the public 3D checks on translation, connected components, morphology and
structure tensor. Do not silently substitute operators with different units
or exterior rules.

Check additional contracts through the selected backend before proposing
public uses. For Float32 YX, `gradient2_into` returns XY fields and
`hessian2_into` and `structure_tensor_into` return XX,XY,YY. The latter
uses two (sigma,radius) pairs, zero exterior and caller scratch.
`sobel2_into` normalizes and uses zero exterior. Stationary points use
`critical_point_dtype(2)` with XY positions. Signed distance uses real
opposite samples on YX and virtual background planes on ZYX. Planar
`edit_into` includes border regions at the size limit. Exact disks use
Euclidean offsets and zero exterior. Packed directional anchors can shift
the footprint. Keep those semantics separate from reflected rank filters.

Current Float32/64 flat ranks and flat morphology use the propagating
kernels directly. For matching Float32/64 smoothing, pass
`policy="auto"` to `gaussian_zyx_into`,
including selected axes and mode sequences. Both qim3d auto and require
use this numerical policy. Keep validation, pass order, public dtypes,
output identity and the local identity shortcut. The binding selects
the kernel with at most one native bounds scan. Do no preliminary
image reductions in qim3d. Check scan counts at the ABI, including zero
for identity and decisive padding. Keep derivative eligibility separate.
Do not pass the policy for integer images, mixed output or derivatives.

The binding selects propagation
for nonfinite samples, negative zero and Float64 magnitude above one
quarter of the maximum, including applicable finite constant padding.
Test the selected symbols on 3D images, including a partial 64-element
block. Compare NaN locations and all other bits against the line kernel.
Ordinary smoothing allows small rounding errors even on constant inputs.
It does not guarantee exact local bounds. Never scan data when the library
is absent or for integer, Boolean or threshold calls.
Compare finite extrema and median exactly. For normalized Gaussian
fixtures use absolute and relative tolerances of 1e-6 for Float32 and
1e-10 for Float64. Check output dtype, shape, skipped axes, immutability,
pointer identity and dispatch separately.

Verify actual native calls for every eligible dtype, source and destination
addresses, bitwise input preservation, the numerical rules above, partial
failure propagation, invalid calls, strict rejection, fallback, saved
pipeline results and classes. Test physical edges and singleton axes.
The qim3d interface takes whole volumes only.

### Dense rectangles and dtype policy

For sizes and full footprints with any side above three, let the binding
choose its separable rectangle kernel automatically. Preserve support
for shifted anchors, dilation reversal, all five modes, top hats and
Boolean XOR. Check single-call dispatch, output identity and exact
results for both rectangle and general paths. Rectangle scratch is at
most six lines of the longest axis. Avoid constructing a Boolean cube
for valid integer morphology sizes. Reject a mismatched library before writes.

qim3d interprets `output` as a destination or dtype specification.
For a matching native dtype object, numeric string or scalar class,
allocate the result once. Preserve SciPy's invalid dtype errors (including
Boolean strings) on the reference path. Keep dtype-changing requests on
the reference backend unless the kernel specifies the exact pair and
intermediate stores. Never cast either image just to qualify for dispatch.

With matching line kernels and adapter, dispatch UInt8
and UInt16 sources with a Float32 or Float64 destination to
`gaussian_zyx_into` for at least one active smoothing axis. Use the same
axes, modes, radii and truncation rules as same-type smoothing. Validate
constant padding in destination precision. Preserve fractional values
through each typed pass, using one scratch line of max(shape) output
elements. Use automatic dispatch on the optimized spatial release. Test unit
impulses, random values, reordered memory exclusions,
explicit output identity and zero-sigma copies. Compare to SciPy with
absolute and relative tolerances 1e-6 for Float32 and 1e-10 for Float64.

For reflected 2D and 3D integer Sobel, use
`sobel_magnitude_into(lib, src, out, directional="wide")` on revision 2.
Allocate the NumPy square-root dtype directly (Float16, Float32, Float64
for signed and unsigned 8, 16, 32 bits). Verify the magnitudes against
widened directional calculations and check that opposite steps have equal
magnitude. Use no directional images in the native implementation.

### Gaussian derivatives and structure tensors

For `filters.gaussian(order=...)`, use the fast first partial when
eligible and the ordered derivative binding for other supported requests.
Use the rolling Float64 path for matching 8–32 bit integer destinations.
Keep unsupported derivatives on the reference path. A scalar order applies on each axis. A single requested
partial requires one destination. Allocating three components to discard
two violates the memory contract. Use the private whole-gradient route
for all three components, and the fused native plan for tensors.

* `gradient_into(src, sigma, out, method=..., boundary="nearest")`
  accepts the sampled derivative (`gaussian`), three-point differences
  after shared smoothing (`centered`) or five-point differences with
  extended smoothing (`centered4`). Output order is Z,Y,X.
  `hessian_into(src, sigma, out, boundary="nearest")` uses centered
  differences with ZZ,ZY,ZX,YY,YX,XX output. These are private adapter
  calls, with a matching dense Float32 or Float64 destination of shape
  (components,Z,Y,X). No new public functions.
* `processing.structure_tensor(volume, sigma=1.0, rho=6.0,
  base_noise=True, smallest=True, visualize=False, **viz_kwargs)`
  retains the reference solver in auto and original. Its handling of
  degenerate eigenspaces and the native solver's timing preclude a
  transparent switch. In require, use
  `binding.tensor_plan(dtype, sigma, rho, vectors="smallest" if smallest else "full", method="gaussian")`.
  The native default selects the largest direction. The plan writes
  descending eigenvalues, so pass `values[::-1]` and, for the full basis,
  `vectors[::-1]` to `apply_into`. Pass the single XYZ vector unchanged.
  Verify destination identity and return the original contiguous allocations.
  Test both shapes on a fiber with known direction and verify each eigenpair
  against the reference solver. Explicit sampled derivatives
  preserve the original nearest, truncate-4 convention. Compare the
  shared-smoothing alternatives privately. Keep qim3d's seeded noise,
  Float32 conversion for integers, Float64 promotion with noise, print
  and visualization. Use the noise buffer as the sum destination.
* Require finite dense 3D inputs with headroom for derivative taps
  and tensor products, scalar scales, positive sampled sigma
  and nonnegative rho. Return ascending values (3,Z,Y,X) and XYZ
  components (3,Z,Y,X) or (eigenvector,XYZ,Z,Y,X), matching the actual
  structure-tensor 0.3.4 output order. Retain separate caller-owned
  destinations until return. No full tensor field or gradient images
  for the fused calculation. Sampled tensor workspace is five XY planes
  plus taps. The five-point method uses ten planes plus edge rows and
  columns. Propagate native failures without retry.
* Test normalized fixtures at absolute and relative tolerances 2e-5
  for Float32 and 1e-10 for Float64 for components and sampled
  eigenvalues. Check sign-independent unit directions for separated
  eigenvalues, full basis orthogonality and eigen-equation residuals.
  Compare signed components on stable examples. Repeated eigenvalues
  admit multiple bases. The native solver can return finite directions
  where the original returns NaNs. Never treat finite differences as
  roundoff changes in the sampled operator.

### Private correlation benchmark

Measure `correlate_into(lib, src, weights, out)` against
`ndimage.correlate(src, weights, mode="constant", cval=0, output=dst)`.
Use finite C-order Float32 ZYX input and normalized asymmetric 3³ taps,
one call, no pixel scratch and a disjoint caller-owned destination.
For inputs in [-1,1] use the upstream bound
|error| ≤ 1e-6 + 1e-6 |Float64 reference| for Float32 rounding.
This benchmark adds no public API.

### Batched eigensolver experiment

Compare the public structure tensor in original and require modes with
an isolated benchmark using ChunkProcessing `a6a1ef9`. Keep the original
sampled derivatives and integration via `structure_tensor_3d`. Its
Float32 fields are XX, YY, ZZ, XY, XZ, YZ. Pass references 0, 3, 4, 1, 5, 2
to the symmetric solver. A centered Hessian from the private helper
uses references 5, 4, 2, 3, 1, 0. Reversing all six as suggested in
the upstream specification interchanges XZ and YY. Never copy or
transpose components.

* For all directions use `symmetric_eigensystem3_into(lib, fields, out)`.
  Supply three value destinations in reverse order followed by the
  three reversed eigenvector rows, keeping XYZ within each row.
* For the smallest direction use `symmetric_eigenvalues3_into(lib, fields, out)`
  and `symmetric_eigenvector3_into(lib, fields, 2, out)`. The six input
  fields remain live and disjoint from both outputs through both calls.
* Only test these routes on Float32 with noise disabled. Keep the seeded
  Float64 default as a separate control. Check every batched result
  against Float64 symmetric decomposition before timing. Use the upstream
  3e−6 matrix-scale tolerance for values and residuals and 2e−6 for
  orthogonality. Compare directions up to sign for gaps above 1e−5
  of matrix scale with identical fields. The fused plan computes its
  own fields with slightly different rounding. Apply the existing
  tensor test's 1% gap rule there and check residuals for all samples.
  A repeated eigenvalue admits multiple valid bases.
  Keep the existing public selection until correctness, memory and
  end-to-end performance justify a switch.

## Dask and verification

Keep the existing `da.from_array(..., chunks=chunks)` when needed and
`.compute()` for Gaussian, maximum, minimum, median and Sobel. Combine
Sobel directions before computing the graph. dask-image maximum uses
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
computational calls change. No new import for users. For an installed
wheel follow the
[installation and acceptance procedure](CHUNKPROCESSING_WHEEL.md).
The source alternative below uses a matching checkout and an absolute
library path. Start a fresh process after changing a build in place.

From the qim3d root, with the project test dependencies installed and a
64-bit Rust toolchain for the optional build, run the following in a POSIX
shell. Use `python -B` or the environment variable below to prevent bytecode
writes to the external checkout.

```sh
python -m pytest -q tests/filters tests/morphology tests/operations tests/segmentation/test_segmentation.py tests/generate tests/processing/test_structure_tensor.py tests/processing/test_chunkprocessing_analysis.py tests/processing/test_local_thickness.py tests/processing/test_translation.py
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
QIM3D_BACKEND=auto QIM3D_TEST_NATIVE=1 python -m pytest -q tests/filters tests/morphology tests/operations tests/segmentation/test_segmentation.py tests/generate tests/processing/test_structure_tensor.py tests/processing/test_chunkprocessing_analysis.py tests/processing/test_local_thickness.py tests/processing/test_translation.py
QIM3D_BACKEND=require QIM3D_TEST_NATIVE=1 python -m pytest -q tests/filters/test_chunkprocessing_native.py tests/filters/test_filters.py tests/morphology tests/operations/test_operations.py tests/operations/test_chunkprocessing_spatial.py tests/processing/test_structure_tensor.py tests/processing/test_chunkprocessing_analysis.py tests/filters/test_chunkprocessing_development.py tests/segmentation/test_segmentation.py tests/processing/test_local_thickness.py tests/filters/test_chunkprocessing_buffers.py tests/processing/test_translation.py
python -m scripts.benchmark_chunkprocessing > "$out/measurements.jsonl"
```

The [paired benchmark](../scripts/benchmark_maximum_calls.py) compares
the first five public filters with unmodified qim3d using `--filters`. Without
that flag it isolates maximum call overhead on macOS or Linux. This
second mode requires `cc` to compile a standalone v1 no-op timing stub.
It uses the same GIL-releasing ctypes interface as the adapter. Run after
the exports above.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
git show 6bebbc4:qim3d/filters/_common_filter_methods.py > "$out/original.py"
git show 6bebbc4:qim3d/morphology/_common_morphologies.py > "$out/morph.py"
git show 6bebbc4:qim3d/processing/_structure_tensor.py > "$out/tensor.py"
for name in operations/_volume_operations operations/_slicing_operations segmentation/_connected_components segmentation/_common_segmentation_methods utils/_misc filters/_common_filter_methods morphology/_common_morphologies; do
    git show "6bebbc4:qim3d/$name.py" > "$out/${name#*/}.py"
done
python -B -m scripts.benchmark_spatial "$out"
python -B -m scripts.benchmark_spatial "$out" --extensions
python -B -m scripts.benchmark_spatial "$out" --round-two
python -B -m scripts.benchmark_spatial "$out" --integer64
python -B -m scripts.benchmark_array_filters "$out/original.py" "$out/morph.py" --original-tensor "$out/tensor.py" > "$out/array-filters.csv"
python -B -m scripts.benchmark_maximum_calls --filters "$out/original.py" > "$out/filters.csv"
for run in 1 2 3; do
    python -B -m scripts.benchmark_maximum_calls "$out/original.py" > "$out/maximum-$run.csv"
done
```

Add `--mixed` to the array-filter benchmark for the newer binding with
Gaussian line kernels. The benchmark requires native execution.

With those exports, `python script.py` tries compatible operations by
default. Set `QIM3D_BACKEND=original` for the control or
`QIM3D_BACKEND=require` for eligible workloads only. See
[compatibility and benchmark results](CHUNKPROCESSING_RESULTS.md).

## Packaging

qim3d remains MIT. The optional MPL-2.0 backend currently uses a
[matched developer build](CHUNKPROCESSING_WHEEL.md). Restore the optional
extras after verifying a uniquely versioned release.
No native binaries or upstream implementation ship with qim3d.

Follow ChunkProcessing's release checklist in its README and
docs/REVIEW.md. Before redistributing binaries confirm the MPL-2.0 coverage,
contributor rights, matching source availability and license information
for each binary, including covered changes. Preserve qim3d's MIT notice
and upstream notices (including Gorpho/pygorpho attribution for morphology
parameters where applicable). Audit linked libraries and fixture provenance
separately. The [pinned fixture snapshot](../tests/fixtures/chunkprocessing/README.md)
is used only by tests.

## Migration assessment

| Candidate | Recommendation and equivalence gate |
|---|---|
| Maximum and minimum | Both centered size-three reductions showed large UInt16 gains. Validate other targets before promoting either. StackProcessing's pairwise maximum is a separate operation. |
| Threshold and histograms | Prefer NumPy for standalone masks. Evaluate merged block counts for integer histograms with exact bins and ties. Preserve subsampling, constant-image exceptions and scikit-image estimators. For [0,0,0,10,10,10] qim3d Otsu returns 0, the StackProcessing midpoint is 5. Intensity statistics select positive values after masking. |
| Median | Use the general plan for even sizes, footprints and singleton constant padding. Keep the reflected odd-cube fast path. |
| Morphology | Use full grayscale plans with flat footprints or safe numeric heights. StackProcessing's separate directional binary approximation has different support. Keep the 3D public contract. |
| Gaussian derivatives, Sobel and gradients | Use reflected unnormalized Sobel with integer promotion. Use one floating destination for sampled derivatives of orders 0–6. Derivative order, sign, smoothing factors and selected axes still matter. |
| Structure tensors, vectors and RGB | Preserve optional seeded noise, ascending eigenvalues, eigenvector choice and component-first (3,Z,Y,X) or (3,3,Z,Y,X) results. RGB overlay uses trailing channels. Never infer channels from extent three. Accept packed strides or separately retained component planes independently when designing future calls. No compulsory .NET packing. |
| Components and distances | Use whole-volume labels, boxes and unsigned EDT. Keep peak selection and watershed flooding in scikit-image. |
| Resampling and interpolation | Use nearest and linear plans or coordinate fields plus prefiltered floating and integer splines. Borrow validated positive-stride sampling inputs. Retain SciPy for higher-order 3D rotations and unsupported layouts. |

The background for the cross-client examples is in ChunkProcessing
spec/README.md and docs/INVENTORY.md. Keep metadata, warnings, saved
results, orchestration, I/O and object construction in qim3d. The
[next binding requests](CHUNKPROCESSING_REQUIREMENTS.md) are deliberately
limited to kernels with an identifiable use or measurement.
