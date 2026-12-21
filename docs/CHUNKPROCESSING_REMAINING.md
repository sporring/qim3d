# ChunkProcessing request for the remaining direct SciPy uses in qim3d

Reviewed against ChunkProcessing `0fffbca` and qim3d `d2d9cc0` plus the
[revision 2 integration](CHUNKPROCESSING_RESULTS.md). This is the active
Section 1 handover. The numbered contracts below preserve the original
request IDs. Only the open portions need development.

## Remaining requests in priority order

| Priority | Request | Acceptance |
|---|---|---|
| P1 | 2. Matching integer Gaussian derivative destinations | Signed floating intermediates and one final saturating conversion within the reviewed budget below |
| P1 | 4. Exceptional floating-point inputs | Consistent results for equivalent supports and execution paths |
| P2 | 6. Borrowed strided views | Slice an interleaved channel without repacking |
| P3 | 9. Sampled Gaussian derivative orders above six | State the validated bound and error budget before increasing it |

Revision 2 closes 1, 3, 5, 7 and 8, the floating destinations of 2 and
order six of 9. Keep the existing generic calls. No additional conversion
API, streaming interface or .NET changes are requested. Widened non-flat
morphology and integer Sobel now run in qim3d's explicit `require` mode.
Automatic selection keeps legacy overflow conventions. Wider adoption
and consistent fallback belong to qim3d.

## Shared contract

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

## 1. Integer spline sampling

Extend `zoom_plan`, `affine_plan`, `rotate_plan` and `sample_into` for
`order=2..5, prefilter=True`. Start with UInt8 and UInt16, then the other
integer types. Match source and destination dtype. Keep endpoint and
pixel-center zoom, inverse coordinates, constant, grid-constant and nearest
exteriors, and borrowed Float64 coordinate fields.

Populate the existing Float64 coefficient field directly from the integer
source. Retain Float64 evaluation through the final sample. Round to nearest
with half ties away from zero, consistent with the existing sampling family,
then saturate once. Keep scratch to one field of `8 × product(nᵢ + 2p)` bytes,
with p = 0 for constant and 12 for nearest and grid-constant. No padded
source or floating output image.

**Acceptance.** Use a high-precision direct spline solve on short signals.
Test exact knots, half ties of both signs, overshoot, singleton axes,
negative coordinates, last-index access and grid edges. A UInt8 result
must clip negative overshoot to 0 and positive overshoot above 255 to 255.
Distinguish coefficient error near a tie from a wrong coordinate or border.

## 2. Integer-source Gaussian derivatives

Extend `gaussian_derivative_into(src, sigma, out, *, order, axes=None,
radius=None, mode="reflect", cval=0, scratch=None)` to integer sources.
All six integer sources to Float32/64 are delivered. Add matching
integer destinations. Preserve sampled derivatives, selected pass order,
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

## 3. Widened integer Sobel magnitude

Extend `sobel_magnitude_into(src, out, work=None, *, directional="wide")`
as an explicit choice alongside the current wrap and saturate choices.
Use reflected boundaries and the existing unnormalized derivative and
smoothing taps. Compute signed directions in Int64. Square and add in
sufficient width, for example UInt128, then take the square root and
convert once. Preserve the current Float16, Float32 and Float64 outputs
for 8-, 16- and 32-bit sources respectively. Avoid directional images.

**Acceptance.** Enumerate the taps using arbitrary-precision integers.
Check a constant field, both ramp signs, singleton axes and opposing
extreme steps for every integer width. An interior unit ramp has magnitude
8 in 2D and 32 in 3D. A 3D UInt32 full-range step normal to one axis
has peak magnitude `16 × (2³² − 1)`. The result must be independent of
the installed SciPy build. qim3d can retire its directional overflow
probe once the new profile is adopted.

## 4. Exceptional floating-point inputs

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

## 5. Per-axis minimum and maximum modes

Allow `grey_plan("minimum" | "maximum", dtype, size=..., origin=...,
axes=..., mode=(...), cval=...)` for separable rectangles on Boolean,
integer and floating arrays. Associate mode, size and origin with each
selected axis in the given order, including negative axes. Support
reflect, mirror, nearest, wrap and constant. Preserve scalar mode behavior
and bounded line scratch. Reject mode tuples on sparse footprints.

**Acceptance.** Compare to independently enumerated successive 1D passes.
Include `axes=(2,0)`, `size=(4,3)`, `origin=(1,-1)`, wrap on X and
constant 7 on Z. Test singleton axes, supports wider than the image,
reversed axis order and invalid tuple lengths.

## 6. Borrowed strided inputs and destinations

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

## 7. Additional dtype combinations

Extend `gaussian_into(src, sigma, out, ...)` to Int8/16/32 and UInt32
sources with Float32/64 destinations, retaining the existing UInt8/16
pairs. Use the requested floating intermediate precision and one typed
line. For `grey_plan` minimum/maximum and `median_plan`, first add integer
sources to Float32/64 output. Select ranks in the original value domain
and convert only the final result. Let the supplied destination select
the pair. Report supported pairs and any pair-dependent workspace before
execution. General standalone casting remains in qim3d.

**Acceptance.** Check negative and fractional smoothing results, integer
extremes, values around 2²⁴, and a unit impulse that would disappear in an
integer intermediate. Confirm output identity and absence of cast images.
Report remaining unsupported pairs rather than silently promoting inputs.

## 8. Two-dimensional labels, boxes and exact Euclidean distance

Extend `label_workspace_len(shape, connectivity)`, `label_into(src,
connectivity, labels, parents)`, `boxes_into(labels, max_label, starts,
stops, present)` and `edt_into(mask, distances, work=None)` to YX.
Use the same Boolean and scalar inputs as ZYX. Connectivity 1 and 2 mean
4 and 8 neighbors. Nonzero is foreground. Return the component count,
with compact positive IDs by first YX occurrence and background zero.
Keep the existing Int32/Intp selection and at most ceil(N/2)+1 matching
unsigned parent entries. Write half-open Intp boxes of shape (n,2) and
Boolean presence flags. Use Float64 unit distances and three longest-axis
lines of scratch. Reuse 3D machinery where equivalent.

**Acceptance.** Two diagonally touching foreground pixels give two
components at connectivity 1 and one at 2. Check late bridges, gaps,
empty foreground, edge boxes and singletons. Compare distances to direct
nearest-zero enumeration. For all foreground use the YX virtual site
(−1,0). A 2×2 image gives `[[1, √2], [2, √5]]`. An artificial leading
Z plane must not change this case. Public rank validation stays in qim3d.

## 9. Gaussian derivative orders above six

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
