# Can ChunkProcessing handle qim3d's image processing?

**Whole-array revision 2 `0fffbca` · 21 December 2026.** Automatic
selection adds integer splines, integer-source Gaussian derivatives to
floating output, sixth derivatives, mixed floating destinations, per-axis
rectangular extrema and YX watershed markers and distances. Explicit
`require` selects widened integer Sobel and non-flat morphology. Keep
the direct SciPy fallback for [remaining cases](CHUNKPROCESSING_REMAINING.md),
including integer derivative output, exceptional floats and strided views.
See [measurements against original qim3d](CHUNKPROCESSING_RESULTS.md).

**Matched extensions `68b8f10` · 20 December 2026.** Automatic selection
now covers direct nearest and linear shear, corrected exterior sampling,
prefiltered Float32/64 spline orders 2–5, mixed floating Gaussian
derivatives through order five and eligible non-flat grayscale morphology.
The matching loader rejects incomplete libraries before dispatch.
The [handover](CHUNKPROCESSING_REQUIREMENTS.md) lists remaining gaps,
including integer spline output, separable extrema with per-axis modes
and unsafe integer morphology votes. Keep the SciPy dependency for now.

**Spatial release `988ba24` · 20 December 2026.** The 18 ndimage
functions in the original direct-use inventory now each have an
eligible replacement. qim3d maps connectivity directly and calls
ChunkProcessing for labels, boxes, EDT, sampling, smoothing and local
filters. New coverage includes a single floating Gaussian partial and
selected axes. See the [contract](CHUNKPROCESSING.md) and
[results](CHUNKPROCESSING_RESULTS.md). This measures operation coverage.
It does not establish parity for every argument or layout. Direct
SciPy imports are now local to reference routes and the optional Sobel
probe. Keep the dependency until the remaining public options have
replacements or a documented optional fallback. Transitive uses of
SciPy are outside this assessment.

**Earlier build at `b4f0f3e`.** The
[current integration](CHUNKPROCESSING.md) includes the new array filters.
Eligible calls to threshold, min, max, median, Gaussian, Sobel, background
estimation and all six flat grayscale operations run with SciPy blocked.
Automatic dispatch includes large rectangles and promoted integer Sobel.
For 32-bit Sobel, qim3d probes the installed SciPy overflow behavior
when available. The explicit native tensor route uses sampled derivatives.
The binding releases the GIL.
See [new measurements](CHUNKPROCESSING_RESULTS.md) and the
[handover](CHUNKPROCESSING_REQUIREMENTS.md) for the next steps.

The inventory and probes below describe the **earlier `63de1e4` snapshot**.
The next workflow target remains a UInt16 volume through Gaussian smoothing,
integer Otsu estimation, a strict Boolean mask and six-connected labels.
Use `QIM3D_BACKEND=original` for reference runs. Measure coverage by the
image-processing operations qim3d dispatches to ChunkProcessing.

## Snapshot and checks

Reviewed 20 December 2026 on macOS arm64, Apple M1. qim3d 1.7.0
`ace1b37` on `chunkProcessingBackend` and ChunkProcessing `63de1e4` on
`main` were clean at the start. Later edits to the sibling's Gaussian
specification and tests are outside the tested pin. StackProcessing
`cfdd1b9` had local edits, including its
integration and requirements. Treat those as context for shared contracts.
The inputs to the comparisons were qim3d and ChunkProcessing only.

* Used CPython 3.12.16, NumPy 2.5.5, SciPy 1.18.1, scikit-image 0.26.0,
  dask-image 2026.5.0 and Rust 1.100.1. Built the matching release library
  outside the source trees. The debug-symbol stripping step warned about
  missing libLLVM. The library loaded and ran.
* All 86 Rust workspace tests, 9 upstream Python binding tests and 9
  original-backend reference filter tests passed. All 51 qim3d filter
  tests passed in auto with native tests enabled, including the 21 that
  also passed separately under require. Used
  `--confcutdir=tests/filters` in a filter-only environment. The full
  application suite and other OS/CPU combinations remain untested here.
* To repeat, use [the local build commands](CHUNKPROCESSING.md#local-reproduction-and-status)
  with the **new** pin above. Also run `cargo test --locked --workspace`
  with that manifest and external target directory, then run
  `bindings/python/test_native.py` and `reference/qim3d/filters.py`
  from the sibling via `python -B` with the qim3d checkout first on
  `PYTHONPATH` and `QIM3D_BACKEND=original` for the reference script.
* The [measured maximum speedups and call costs](CHUNKPROCESSING_RESULTS.md)
  are historical, from `75ed471`. No new performance claims follow from
  these correctness checks. In particular, timings for zero-padded median
  or .NET plane calls cannot predict reflected Python median performance.

### What the current interfaces actually provide

At `63de1e4`, compare `bindings/python/_native.py`,
`crates/chunkprocessing-ffi/include/chunkprocessing.h`,
`crates/chunkprocessing/src/` and `spec/operations/cpu-extension.md`
in ChunkProcessing. The Rust API, C exports and Python adapter have
different coverage.

| Available at this pin | What qim3d can use |
|---|---|
| Python ctypes, GIL held | Strict UInt16 threshold and one-call dense UInt16 maximum are integrated. Float32 plane correlation is a benchmark control only. |
| Additional C and .NET calls | Median planes, axis passes, UInt16 fixed correlation, binary line plans, RGB, planar vectors, arithmetic, byte logic, casts, histogram, statistics, projections and moments. No matching Python wrappers for these additions. |
| Rust without corresponding Python calls | Selected-axis UInt16 extrema on ranks 1–4, Gaussian with two numerical conventions, Sobel, geometry, tensors, labels, object edits, distance, spectral and registration routines. Some need different numerical rules or output types. |
| Storage model | Rust windows support dense views, abutting slabs and regular local grids. One writable view per destination, full XY output required by Gaussian. Only the whole-array interface is in scope for qim3d. |

### Direct comparisons with unbound Rust kernels

A temporary Rust probe linked against the optimized `chunkprocessing` crate.
It used `Window::whole`, exact-length destinations and the indicated
workspaces. Compared the complete arrays in Python. These checks isolate
kernel behavior from binding availability.

| Probe | Result on this host | Decision |
|---|---|---|
| `minimum_into`, all axes, versus `filters.minimum(a, 3)` and `morphology.erode(a, 3)` | Zero differences in either comparison | Bind once for both eligible subsets. |
| `filters::median_into`, radius 1, 27 UInt16 scratch elements | Zero differences with `mode="constant", cval=0`. **434 of 819** samples differed with the default reflect mode. | Add reflection in Rust. Never treat a slab edge as exterior. |
| `GaussianMode::ZyxReflect`, default radii, UInt16 | **1,600 of 1,600** singleton outputs matched `filters.gaussian` exactly. | Bind this plan and test wider data and target builds. |
| `objects::connected_components_into` versus `scipy.ndimage.label` | All IDs matched on **24 of 24** masks. Rust produced UInt32, SciPy Int32. | Provide a checked signed destination and independent box extraction. |
| `filters::sobel_into` on a 5³ Float32 unit X ramp | Center 2 versus qim3d 32 | Add unnormalized reflected derivatives with qim3d arithmetic. |
| `geometry::resize_into`, linear, one Float32 voxel 7 expanded to 1×1×3 | [7, 0, 0] versus [7, 7, 7] from `ndimage.zoom` | Resolve singleton coordinates explicitly. |
| `reductions::otsu`, keys [0, 10], counts [3, 1] | 5 versus qim3d 0.0 for UInt16 [0, 0, 0, 10] | Reuse counts and implement the scikit-image selection rule. |

For reproduction use C-order shape (7, 9, 13), linear index i starting at
zero and `a[i] = (7919*i + 13) % 65536` computed in wide integers.
Mask k has byte 255 where `(a[i] + 997*k + i*i) % 29 < k+1` and 0
elsewhere, for k from 0 through 23. Use 411 UInt32 parent entries.
The Gaussian sweep used independent shape (1, 1, 1) inputs 1, 7, 255
and 65535, isotropic sigma i/100 for i from 1 through 400, and two
UInt16 scratch elements. The Otsu input shape (1, 1, 4) also triggers
a grayscale warning in the pinned reference.

On the [proposed segmentation fixture](CHUNKPROCESSING_REQUIREMENTS.md#p1-segmentation-workflow),
the Rust ZYX Gaussian matched all 5,083 samples from qim3d. The UInt16
histogram matched all 65,536 NumPy counts. Rust Otsu on keys 0…65535
returned 14030, while qim3d returned the Python float 13775.0. At this pin,
strict native Threshold raised NotImplementedError for that float. The
new integration accepts exactly integral, in-range Python floats. Supplying
the exact integer 13775 to the Rust strict comparison produced the same
mask as qim3d. All six-connected Rust IDs then matched SciPy. Box
expectations came from `ndimage.find_objects`. This checked the kernels
independently, with the reference threshold supplied at the mismatch.

## Direct dependency inventory

An AST scan of all 69 Python files under `qim3d/` found 17 importing one
or more of the five target libraries. There are 12 files importing SciPy,
six importing scikit-image and one each importing dask-image,
structure-tensor and localthickness. Counts overlap. This includes local
imports and functions selected from dictionaries. Tests, examples in
docstrings and transitive imports are outside those counts.

| Source in qim3d | Current dependency and work to cover |
|---|---|
| [Filters](../qim3d/filters/_common_filter_methods.py) | SciPy Gaussian, minimum, maximum, median and directional Sobel. Four dask-image filters compute eagerly. scikit-image ball and white top hat. Classes and saved pipeline outputs share these paths. |
| [Morphology](../qim3d/morphology/_common_morphologies.py) | SciPy grayscale dilation, erosion, opening, closing and both top hats. Keep method string `scipy.ndimage`, validation and forwarded kwargs. |
| [Operations](../qim3d/operations/_common_operations_methods.py) | Seven scikit-image threshold estimators. `remove_background` also depends on even median and ball top hat. `make_hollow` needs Boolean minimum. |
| [Slicing](../qim3d/operations/_slicing_operations.py) and [warps](../qim3d/operations/_volume_operations.py) | SciPy coordinate sampling. Random slices use constant exterior and optional trailing channels. Shear, curve, stretch and twist default to order 1, nearest exterior, and currently build large coordinate grids. |
| [Generation](../qim3d/generate/_generators.py) and [collection](../qim3d/generate/_aggregators.py) | SciPy zoom, orders 0–5, and rotate with order 1 and reshaping. Preserve generated shapes, seeds and dtype. |
| [OME-Zarr](../qim3d/io/_ome_zarr.py) | SciPy zoom for pyramid levels and per-block grid-constant zoom. Separate coarsen and legacy ome-zarr resize routes. Preserve current block rounding, cropping and level metadata. |
| [Mesh](../qim3d/mesh/_common_mesh_methods.py), [utility](../qim3d/utils/_misc.py), [viewer](../qim3d/viz/_data_exploration.py) | Nearest zoom for mesh precision and previews. Viewer also calls scikit-image profile_line. Contouring, Fortran flattening and mesh objects have separate contracts. |
| [Colormaps](../qim3d/viz/colormaps/_segmentation.py) | scikit-image Lab to RGB on individual colors. Low compute priority, still an import to resolve. |
| [Components](../qim3d/segmentation/_connected_components.py) | SciPy structure generation, label and find_objects. Keep sizes, crops, ID gaps after filtering and Python object methods. |
| [Watershed](../qim3d/segmentation/_common_segmentation_methods.py) | SciPy exact EDT and marker labeling, scikit-image peak selection and watershed. Each stage affects public IDs. |
| [Detection](../qim3d/detection/_common_detection_methods.py) | scikit-image blob_dog, followed by radius conversion and rasterization in qim3d. |
| [Structure tensor](../qim3d/processing/_structure_tensor.py) | structure-tensor 0.3.4 uses SciPy Gaussian derivatives and integration with nearest boundaries. Rust currently smooths, then finite-differences, with zero exterior. |
| [Local thickness](../qim3d/processing/_local_thickness.py) | localthickness 0.1.3 uses edt, iterative weighted dilation and SciPy coordinate sampling for scaled results. |

In the pinned `structure_tensor/st3d.py`, the six planes are XX, YY, ZZ,
XY, XZ, YZ. Rust orders them XX, XY, XZ, YY, YZ, ZZ. Both layouts are
compatible with qim3d because it returns only eigenvalues and eigenvectors.
Rust can keep its native order through eigendecomposition without repacking.

A direct wheel probe on a
7×9×13 Float32 constant of ones without noise gave all-NaN eigenvectors.
Adding qim3d's seed-0 noise promoted the input and results to Float64 and
produced finite vectors. The full basis swaps the first two axes as a
view.

In `localthickness.py`, the iterative update depends on the current
radius field. A distance transform alone cannot produce the result.
Local thickness was source-reviewed only.

Several NumPy operations also offer memory savings.
[Intensity statistics](../qim3d/features/_common_features_methods.py) select
positive samples after masking and use population standard deviation.
`fade_mask` and RGB overlay allocate substantial temporaries. NumPy slicing,
padding and `trim` have their own semantics, including removal of empty
interior planes. There is no direct image-processing consumer here for the
Rust FFT, registration, PCA or arbitrary 3D correlation. Keep these out
of the first Python binding milestone.

## Verifying backend coverage

1. **One workflow with no reference computation.** Add a test that records
   the actual native entry for every stage of the workflow above and fails
   on any reference computation. The updated `require` checks Threshold, extrema,
   median and Gaussian. A green run through other functions proves nothing about their
   backend. Compare labels, sizes and boxes to the original end to end.
2. **All covered public operations.** Expand by tested combination of
   rank, dtype, layout, parameters, output and execution mode. Keep the
   reference backend while any supported case, warning, error, subclass,
   Dask route or third-party convention still depends on it. Track real
   fallback reasons in tests. Require correctness and an end-to-end speed
   or memory benefit before promoting an automatic route.
3. **Check direct calls in qim3d.** Use the inventory above to track which
   call sites still invoke reference kernels. In strict tests, instrument
   the qim3d call sites and assert native execution for each supported
   operation. Keep SciPy available for comparison and fallback.

NumPy remains the array interface and Dask remains the scheduler. Keep ML,
rendering, codecs, storage and mesh object APIs with their current owners.
