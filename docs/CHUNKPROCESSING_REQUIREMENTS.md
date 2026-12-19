# Requests for the ChunkProcessing development thread

The qim3d experiment uses ChunkProcessing `d34fbdd`, ABI v1. The existing
Python probe suffices for strict UInt16 threshold and centered 3D UInt16
maximum. The signatures below are proposed Python interfaces for the
independent library. Keep the existing .NET entry points, window model,
pool ownership and scheduling intact. See [measurements](CHUNKPROCESSING_RESULTS.md).

## Shared constraints for all requests

* Synchronous CPU work on existing native-endian, aligned, C-order NumPy
  buffers with X fastest. Read-only sources are valid. Require actual storage
  for every reachable sample. Validate rank, dtype, active byte lengths,
  coordinates, coverage, alignment, writeability and disjointness (including
  scratch) before writes. Use checked arithmetic and global 64-bit origins.
* Hold all owners to completion. Never retain borrowed addresses on return.
  No implicit casts, transposes, assembled halos, expanded result crops or
  internal thread pools. Return the supplied ndarray by identity. The caller
  guarantees immutable inputs and exclusive output during execution.
* Distinguish unsupported calls before writes from failed execution. Report
  invalid descriptors and short buffers as ValueError, contain panics and
  signal execution failures as RuntimeError. A partial result is unusable.
  Test destination guards, invalid calls with no writes, unchanged sources,
  pointer identity and the peak and count of allocations independently.

## P0 · Batch maximum over dense volumes and borrowed slabs

`maximum_u16_into(src, out)` takes nonempty 3D UInt16 arrays of equal shape.
Use a single Rust call with `Window::whole` and `maximum_into` on all axes.
Provide the stream form
`maximum_u16_slabs_into(shape_zyx, slabs, z_start, out)`. Each slab is
`(global_z, array_zyx)` with full XY and positive depth. Allow separate
owners, uneven depths and a singleton list. Emit exactly
`[z_start, z_start + out.shape[0])` at full XY. Reuse `Window::slabs` and a
positioned `ImageViewMut`. Support extra available coverage. Check that the
ordered slabs abut and cover the required one-plane halo on both sides
clipped only at physical edges.

Centered size three, origin zero, half-sample reflection. Match
`scipy.ndimage.maximum_filter(src, 3)` exactly. No pixel scratch, constant
dense metadata, O(number of local owners) slab descriptors. Preserve the
plane ABI for .NET. Reuse its active-length and status rules if extending C.

**Acceptance.** Compare one call with the current Z calls on the five main
shapes and the 512×16×16 case, each with a preallocated output. Record time, native
call count, copied bytes and RSS. Run maximum.json, singleton XYZ, gaps,
reordered slabs, short final blocks and impulses on each side of every
split. Check pointer reuse while sliding by one plane. At fixed block depth
and concurrency, retained live bytes must plateau as stream depth grows.

## P0 · A separately installable Python binding

Provide `chunkprocessing.threshold_u16_into(src, level, out)` and the dense
maximum above. Follow the matching-build contract in ChunkProcessing
`spec/bindings.md`. Verify required symbols when testing each packaged
wrapper and library pair and keep the ABI guard at load time. Preserve
the existing threshold contract
for ranks 1–4 including empties, Python int levels 0–65535 and strictly
greater comparison. Require same-shape one-byte NumPy bool output. Pass its
actual address as bytes and write only 0 or 1. Keep the Rust comparison
choice and .NET inclusive UInt8 destination. One call, zero pixel scratch.
Benchmark against NumPy bool with both fresh and reused results. Avoid any
additional scan just to validate the produced mask.

Use PyO3 or an equivalent compiled adapter. Release the GIL around suitable
long kernels only after securing storage and enforcing the borrowing
contract. Avoid Python callbacks inside the released section. Check
concurrent disjoint arrays, owner lifetime under garbage collection, error
cleanup and actual overlap of independent workers. Compare with the
GIL-held ctypes probe and serial Rust. Do not promise parallel speedup
for small memory-bound masks.

**Acceptance.** Repeat threshold-u16.json including equality, extremes
and every rank, inspect exact bytes and destination pointer, and repeat
maximum checks. Install prebuilt wheels without Rust on supported CPython
3.12–3.14 Windows, macOS and Linux targets. Check ABI/version mismatches,
missing optional dependency, unrelated imports, notices and matching source
archives before a qim3d optional dependency is proposed.

## P1 · Expose the SciPy Gaussian convention

`gaussian_zyx_into(src, sigma, radius, out, workspace)` takes nonempty 3D
UInt16 or Float32, same shape and dtype output, and a writable flat buffer
of that dtype with at least 2 × Y × X elements. Use
`Gaussian::new(sigma, Some(radius), GaussianMode::ZyxReflect)`,
`workspace_len` and `apply_u16` or `apply_f32`. Require three finite
Float64 sigmas > 1e-15 and three nonnegative integer radii, all in ZYX.
For streaming, extend with global domain, slabs and output origin as for
maximum, substituting the Z radius. Permit full XY planes or groups.
Account for O(sum of tap counts) plan storage separately. Avoid full
intermediate volumes and rebuilding the plan for each plane.

qim3d will resolve scalar or per-axis parameters, order zero, axes (0,1,2)
in that order, reflect mode and truncate (default 4.0). Each default radius
is floor(truncate × sigma + 0.5). Explicit radius overrides truncate.
Keep other axes/orders/modes, skipped axes, unsupported kwargs, nonfinite
cases, output conversions and aliases on SciPy. Do not scan large Float32
images to test finiteness. Establish special-value behavior before general
Float32 dispatch.

**Acceptance.** Match SciPy Float64 taps and accumulation, storing output
dtype after Z, Y and X separately. UInt16 truncates after every pass.
Leave XYZ zero exterior and nearest-even saturation available independently
to StackProcessing. Compare intermediate planes and final output for
gaussian-3d.json and gaussian-singletons.json, anisotropic sigmas, radius
zero, wide halos, physical ends and rounding cases around integer
boundaries. On the pinned build the singleton value 7 at sigma 2.5 ends at
4. Test around radius 10 where the observed fused versus separately rounded
products can change. Check coefficient normalization and the math library
on each supported SciPy/platform build. Gate UInt16 on exact results.
For the reviewed finite Float32 fixtures allow absolute error ≤
1e-6 + 1e-6 × |SciPy|, matching the upstream fixture budget for Float32
rounding near zero and at scale. Check NaN locations, infinities and
signed zero separately before expanding scope. Reject a short workspace
before changing either buffer.

## P2 · Reuse the window machinery selectively

* `minimum_u16_into(src, out)` and `minimum_u16_slabs_into(shape_zyx, slabs,
  z_start, out)` should share maximum's validation, ownership, no-scratch
  bound and tests. Require exact size-three reflected SciPy minimum.
  Use a positive constant image to catch incorrect zero padding.
* `correlate_f32_slabs_into(shape_zyx, slabs, z_start, weights, out)`
  should reuse `convolve_into` for full XY finite Float32 inputs, odd dense
  3D Float32 taps and matching disjoint Float32 output. Use zero exterior,
  half-kernel halo, unflipped weights, finite representable sums, no pixel
  scratch and one call per output group. Check [10,20,30] with [1,2,3]
  gives [80,140,80], missing interior planes, and normalized asymmetric
  taps against SciPy Float64 correlation within the bound above on [-1,1].
  No immediate public qim3d consumer.
* For a Dask prototype, `maximum_u16_grid_into(shape_zyx, cell_zyx, views,
  origin_zyx, out)` should take a local X-fastest rectangular table of
  (global ZYX origin, UInt16 array) cells clipped at the domain. Use the
  same semantics as maximum, allowing partial XY output. Check coverage
  of faces, edges and corners before writes. Test a missing diagonal cell,
  nonzero first cell, uneven tails and the shared seam fixture. Compare
  all output boxes with one full SciPy call. Measure local table and owner
  capacity against map_overlap including transport, with no assembled
  input and no grid-sized global index.
