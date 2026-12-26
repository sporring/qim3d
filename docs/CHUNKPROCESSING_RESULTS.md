# ChunkProcessing experiment

## Packed binary validation

The [binary input check](CHUNKPROCESSING.md#packed-two-level-validation)
in watershed and local thickness can reuse one packed mask for both
counts. These timings cover validation alone. Distance transforms,
segmentation, Otsu estimation and thickness computation are excluded.

| UInt16 shape | Original ms | Packed ms | Speedup | Original peak bytes | Packed peak bytes |
|---|---:|---:|---:|---:|---:|
| 32 × 128 | 0.0148 | 0.0219 | 0.67× | 11,277 | 1,760 |
| 64 × 128 | 0.0263 | 0.0231 | 1.14× | 19,469 | 2,224 |
| 32 × 64 × 64 | 0.3522 | 0.0436 | 8.08× | 265,229 | 17,568 |
| 31 × 65 × 97 | 0.5345 | 0.0574 | 9.31× | 393,995 | 25,616 |
| 64 × 96 × 128 | 2.1207 | 0.1850 | 11.46× | 1,575,949 | 99,488 |
| 128 × 256 × 256 | 22.8544 | 1.7516 | 13.05× | 16,780,301 | 1,049,760 |

Measured the [driver](../scripts/benchmark_packed_validation.py) on Apple
M1, Python 3.12.16 and NumPy 2.5.5 with ChunkProcessing `ffe7c84`, release
build, one worker. Run from the qim3d root with
`python -m scripts.run_chunkprocessing -- -m scripts.benchmark_packed_validation`.
The driver alternates original and required modes, excludes two warm-ups
and takes the median of 11 calls. Allocation peaks use a separate
`tracemalloc` run, excluding the input and native stack. Timing varied
with concurrent work. The table uses random zero and 65535 levels.
Replacing the last voxel with 45 also produced the correct rejection
at every size. Automatic dispatch keeps NumPy below 8192 samples based on
the small-image crossover. Other processors remain unverified.

Feature preparation needs a dense result for mesh conversion. In a separate
64 × 96 × 128 UInt16 trial, direct Boolean threshold and in-place ROI
intersection took 0.053 ms, compared with 0.270 ms for packed threshold,
packing the Boolean ROI, packed AND and unpacking. These are isolated
predicate timings. Leave ordinary Boolean outputs dense and retain the
existing feature path.

## Gaussian propagation

**ChunkProcessing now chooses the smoothing kernel.** Verified the
`policy="auto"` binding at `cf0ed66` through `qim3d.filters.gaussian`
on qim3d `11244d6` plus this change. On the signed normal fixture,
the public call ran **2.88×** as fast as original qim3d. The last
column measures the same automatic policy directly in the binding.
Both include the native bounds check when needed.

| Input | Original median ms | Integrated warm-up ms | Integrated median ms | Speedup over original qim3d | Binding auto median ms |
|---|---:|---:|---:|---:|---:|
| Float32 positive | 14.15 | 5.07 | 4.91 | 2.88× | 4.94 |
| Float32 mixed signs | 13.63 | 4.32 | 4.60 | 2.96× | 4.55 |
| Float64 positive | 13.55 | 4.69 | 4.67 | 2.91× | 4.67 |
| Float64 mixed signs | 14.51 | 5.60 | 5.20 | 2.79× | 5.18 |
| Float64 normal | 14.06 | 4.98 | 4.88 | 2.88× | 4.97 |
| Float64 normal with one NaN | 14.49 | 14.09 | 14.20 | 1.02× | 14.38 |
| Float64 adjacent extreme blocks | — | 13.92 | 14.33 | — | 14.25 |

For the normal fixture, forcing standard smoothing in the binding
took 4.13 ms and forcing propagation took 13.64 ms. Small differences
between binding and integrated timings include run-to-run variation.
The preceding `15437cc` integration with host checks measured 2.92×
on the same fixture in a separate run. The reason for changing dispatch
is to maintain a single numerical policy and avoid duplicate scans.

Run `python -B -m scripts.benchmark_gaussian_policy` with the
[matched build](CHUNKPROCESSING.md#local-reproduction-and-status).
The [driver](../scripts/benchmark_gaussian_policy.py) uses a 64×96×128
volume, sigma 1, default radius 4, reflection, ZYX passes and one reused
destination. It alternates route order over 12 rounds, reports the first
and second calls separately and takes the median of the last ten.
The public routes include argument validation, dispatch and scratch
allocation. Each call overwrites a NaN-filled destination by identity.
Execution used Apple M1, macOS arm64, one worker, Python 3.12.16,
NumPy 2.5.5 and SciPy 1.18.1. Other processors remain unverified.

Seed 16 supplies the positive and mixed-sign uniform data. Seed 42
reproduces the three upstream Float64 normal fixtures. Compare complete
ordinary results with original qim3d using absolute and relative tolerances
of 1e−6 for Float32 and 1e−10 for Float64. Check exceptional outputs
against the scalar line kernel by NaN location and every other bit.
One NaN also matched original within tolerance. For adjacent blocks at
±Float64 max, original produced 8,400 nonfinite samples. All native samples
were finite, so no speedup is reported for that case.

The optimized ZYX traversal uses the existing two planes (196,608 bytes
for this Float64 shape) and three fixed arrays totaling 1,536 bytes.
Reordered axes can use the line path. In 48 additional comparisons against
the earlier propagation kernel at `ee442cf`, all NaN locations and all
other bits matched across both precisions, four shapes and six boundary
settings. The public dispatch tests check both automatic and required
selection, an incomplete 64-element block, negative zero and extreme
finite padding.

### Earlier measurements at ee442cf

Unconditional propagation on mixed-sign Float32 and Float64 took about
four times as long as original qim3d. The integrated path already used
the finite-data check.

Speedups below divide original qim3d time by each candidate time.
The integrated column includes qim3d validation and dispatch.
The other two columns call the matched adapter directly.

| Input | Integrated qim3d | Direct standard | Direct propagate | Integrated warm-up ms | Original → integrated median ms |
|---|---:|---:|---:|---:|---:|
| Float32 positive | 3.81× | 3.91× | 3.72× | 4.31 | 14.27 → 3.75 |
| Float32 mixed signs | 3.78× | 4.10× | 0.25× | 3.46 | 14.88 → 3.93 |
| Float64 positive | 3.03× | 3.28× | 0.24× | 5.28 | 14.42 → 4.76 |
| Float64 mixed signs | 3.05× | 3.39× | 0.24× | 4.72 | 14.62 → 4.80 |

In a separate mixed-sign run, the current NumPy checks took 0.12 ms
and 0.29 ms for Float32 and Float64. The binding's `float_bounds`
took 0.27 ms and 0.56 ms respectively, best of four batches of 30.

## Exact Int64 and UInt64 pixels

On 21 December 2026, compared the public functions at qim3d `6bebbc4`
with this integration over `54d080c` using ChunkProcessing `1b2cb73`.
Apple M1, macOS arm64, one worker, Python 3.12.16, NumPy 2.5.5 and
SciPy 1.18.1. The [spatial benchmark](../scripts/benchmark_spatial.py)
uses `--integer64` with the [original modules](CHUNKPROCESSING.md#local-reproduction-and-status).
Each speedup divides the original median by the required-native median
over ten alternating rounds after two warm-ups. Each candidate made one
verified native call. Timings include output allocation.

| Public call | Int64 | UInt64 | Int64 warm-ups | UInt64 warm-ups | Traced peak MiB, original → native |
|---|---:|---:|---:|---:|---:|
| Threshold > 32768 | 0.90× | 0.90× | 1.33 / 0.86 | 0.90 / 0.88 | 0.75 → 0.75 |
| Minimum 3³ | 17.65× | 19.04× | 18.26 / 19.35 | 13.71 / 18.38 | 6.00 → 6.00 |
| Maximum 3³ | 18.79× | 19.44× | 15.91 / 15.33 | 19.47 / 15.71 | 6.00 → 6.00 |
| Median 3³ | 2.49× | 2.37× | 2.43 / 2.38 | 2.39 / 2.32 | 6.00 → 6.00 |
| Connected components | 3.05× | 3.35× | 3.58 / 3.60 | 2.47 / 3.17 | 3.02 → 4.50 |
| Random 96 × 128 slice | 1.91× | 1.87× | 1.84 / 1.77 | 1.98 / 1.85 | 2.42 → 0.42 |

Both dtypes used the same read-only 64 × 96 × 128 inputs. The filter
and slice data span 0–65535 (seed 20261220), the slice uses seed 42
and labeling uses separated blocks of ones. Every output matched
exactly. These inputs also fit the original backend's floating
intermediates. The [precision tests](../tests/operations/test_chunkprocessing_spatial.py)
use independent expectations near the integer limits, including exact
rational arithmetic for an oblique slice.

Threshold remained faster in NumPy. Both paths write a single Boolean
array. The labeler trades a predictable UInt32 parent buffer for speed
on this sparse fixture. The peak measures a separate warm call using
`tracemalloc` including output and Python-visible scratch, excluding inputs
and untraced native allocations. Results apply to this machine and input
distribution. See [eligibility and the public regression audit](CHUNKPROCESSING_REMAINING.md#issue-8-integration).

## Batched symmetric eigensystems

**Keep the current selection.** On 21 December 2026 the new standalone
solver saved memory and improved Float32 eigenpair accuracy, but slowed
both structure-tensor calls. The existing fused plan used the least memory.
The [next request](CHUNKPROCESSING_REQUIREMENTS.md#delivered-analysis-and-remaining-tensor-work)
is to profile the faster root calculation inside the fused plan, where
it can reuse the six accumulation buffers and compute the roots once.

Speedup is original qim3d time divided by candidate time. The batched
experiment retains the original derivative and integration stages.
The fused path is the existing `require` mode. Peaks include newly
allocated outputs and temporary arrays. Columns with three numbers
give original, batched and fused in that order.

| Z × Y × X | Output | Median ms | Batched speedup | Fused speedup | Peak traced MiB |
|---|---|---:|---:|---:|---:|
| 48 × 64 × 96 | Smallest, noise off | 76 / 100 / 135 | 0.77× | 0.57× | 18.28 / 13.50 / 6.87 |
| 48 × 64 × 96 | Full, noise off | 77 / 96 / 136 | 0.80× | 0.56× | 25.03 / 20.25 / 13.62 |
| 48 × 64 × 96 | Default | 96 / — / 147 | — | 0.65× | 38.53 / — / 15.99 |
| 64 × 96 × 128 | Smallest, noise off | 432 / 486 / 538 | 0.89× | 0.80× | 48.75 / 36.00 / 18.24 |
| 64 × 96 × 128 | Full, noise off | 272 / 391 / 427 | 0.69× | 0.64× | 66.75 / 54.00 / 36.24 |
| 64 × 96 × 128 | Default | 272 / — / 397 | — | 0.69× | 102.75 / — / 42.47 |

The default seeded noise promotes input to Float64. Only Float32 is
available for the standalone batched calls. With six existing Float32
fields, solving for all values and one direction required two native
calls and two root calculations. Solver-only speedups were 0.26–0.27×
against `structure_tensor.eig_special_3d`. The one-call full system
achieved 0.35–0.36×. StackProcessing's F# loop has a different baseline.
The new solver avoids the reference solver's scratch, but both need
six live input fields in addition to the results. The fused plan
uses the outputs to accumulate those fields.

### Accuracy and other uses

For identical Float32 fields, the batched eigenpairs passed the
[matrix checks](CHUNKPROCESSING.md#batched-eigensolver-experiment)
against Float64 LAPACK. On the smaller random volume the maximum
direction error up to sign was 5.01e−8 or less for separated roots.
The fused calculation's independently rounded fields gave a maximum
direction difference of 1.96e−4 near clustered roots, below 7e−6 for
well-separated roots. Its maximum scaled residual was below 2.7e−7.

An independent check of all three eigenvectors used the maximum
absolute component of Av − λv divided by the largest absolute matrix
entry at each voxel. The table gives the worst residual on the same
fields with noise disabled. The original solver can lose accuracy even
when it returns finite vectors. Timings compare the same mathematical
task with different numerical behavior.

| Float32 input | Original | Batched |
|---|---:|---:|
| 48 × 64 × 96 random volume | 0.137 | 5.96e−8 |
| First 48 × 64 × 96 samples of `fibers_150x150x150` | 0.212 | 9.18e−8 |
| 7 × 13 × 17 ramp along X | All 4,641 vectors nonfinite | 0 |

The ramp has a repeated eigenspace. Its finite basis does not establish a
unique orientation. Even away from ties the two sign conventions differ.
The private centered Hessian can feed these kernels directly using the
[corrected component mapping](CHUNKPROCESSING_REQUIREMENTS.md#delivered-analysis-and-remaining-tensor-work).
No other existing qim3d operation solves symmetric 3 × 3 systems.
The visualization functions consume existing eigenpairs.

Prepared dense histogram equalization at this pin is ordered rank
replay for 8- and 16-bit integers. Equal intensities can receive
different outputs. There is no matching Python binding or current
qim3d equalization operation. Histogram plots need counts, and
intensity rescaling needs a consistent mapping for each input value.
Neither is a candidate for this kernel.

### Reproduction

Apple M1, macOS arm64, one worker, Python 3.12, NumPy 2.5.5, SciPy
1.18.1 and structure-tensor 0.3.4. Use the [local build steps](CHUNKPROCESSING.md#local-reproduction-and-status)
with an isolated checkout of ChunkProcessing `a6a1ef9` and qim3d
`54d080c` plus this [benchmark](../scripts/benchmark_tensor_eigen.py).
The input is standard normal Float32, seed 42, σ = 1 and ρ = 6.
The [measurements](chunkprocessing-tensor-eigen.csv) include two
warm-ups, the median of ten calls with alternating order and a separate
warm `tracemalloc` peak. The peak excludes input data and untraced native
allocations. The larger run had variable system load, especially during
the smallest-direction case. Compare routes within each case.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
git show 6bebbc4:qim3d/processing/_structure_tensor.py > "$out/tensor.py"
python -B -m scripts.benchmark_tensor_eigen "$out/tensor.py"
python -B -m scripts.benchmark_tensor_eigen "$out/tensor.py" --shape 64 96 128
QIM3D_TEST_NATIVE=1 python -B -m pytest -q tests/processing
```

## Whole-array revision 2 · 21 December 2026

Compared the original public qim3d functions from `6bebbc4` with
`d2d9cc0` plus this integration. The isolated ChunkProcessing release
build used a worktree snapshot over `b5e344f`. Its files were verified
against the subsequent commit `0fffbca`. StackProcessing was at
`32760545` at inspection. Local Apple M1, macOS arm64, CPython 3.12,
NumPy 2.5.5 and SciPy 1.18.1. Linux and Windows remain unverified.

| Public call | Speedup over original qim3d | Warm-up ratios | Peak traced MiB, original → integrated |
|---|---:|---:|---:|
| Maximum 3³, UInt32 → Float32 | 29.73× | 30.71 / 33.34 | 3.00 → 3.00 |
| Minimum (4,3) on X,Z with wrap and constant 7, UInt16 | 2.35× | 2.40 / 2.23 | 1.50 → 1.50 |
| Median 3³, UInt16 → Float32 | 2.48× | 2.47 / 2.42 | 3.00 → 3.00 |
| Gaussian smoothing, UInt32 → Float32 | 2.16× | 2.09 / 1.99 | 3.00 → 3.00 |
| Gaussian X derivative, UInt16 → Float64 | 1.34× | 1.39 / 1.41 | 6.01 → 6.00 |
| Gaussian sixth X derivative, Float32 | 1.31× | 1.30 / 1.22 | 3.01 → 3.00 |
| Widened Sobel, UInt16 → Float32 | 1.01× | 1.01 / 1.00 | 9.03 → 3.00 |
| Cubic stretch, UInt16, X by 4 per side | 1.73× | 1.71 / 1.72 | 55.15 → 13.84 |
| Watershed, 96×128 Boolean mask | 1.30× | 1.36 / 1.31 | 0.41 → 0.41 |

Run [benchmark_spatial.py](../scripts/benchmark_spatial.py) with
`--round-two` and the [original modules and thread limits](CHUNKPROCESSING.md#local-reproduction-and-status).
Single worker, 64×96×128 unless indicated, seed 20261220, σ = 1.
Compare full outputs before timing, with one observed native call per
kernel (EDT and marker labeling for watershed). Require exact dtype,
shape and values except for Gaussian calculations with absolute and
relative tolerances 2e−5 for Float32 and 1e−10 for Float64. Sobel uses
values 0–7 so even the original squared sums fit in UInt16. Its main
gain is memory. Use the separate extreme-step tests to check correctness
when overflow makes direct speed comparisons misleading.

Alternate original and `require` calls, discard two warm-ups and divide
the original median by the integrated median of ten calls. Include Python
dispatch, plan construction and output allocation. Each traced peak is
a separate warm call including NumPy buffers. Native allocations outside
tracemalloc and peak RSS are unmeasured. The mixed maximum's 3 MiB is
the final output. Cubic stretch needs a padded coefficient field but
avoids three full coordinate fields.

| Overlapping targeted pytest runs | Result |
|---|---|
| Before integration, new matching build | 308 passed |
| Original backend, public regression subset | 66 passed |
| Automatic selection with native checks enabled | 337 passed |
| Strict native subset | 239 passed |
| No binding or library configured | 121 passed, 216 skipped |

The SciPy-blocked subprocess executed mixed maximum, per-axis minimum,
sixth derivative, integer cubic zoom and YX labels. The previous matched
`68b8f10` pair still ran same-type maximum and correctly fell back in
auto or rejected seven newer requests in require.

An additional comparison (seed 42) across six integer types and shapes
(5,7), (1,4,7) and (3,5,7) passed 1,800 extrema, 720 Gaussian and
180 sparse median cases (each median checked four times). Of 144 spline comparisons, 143 agreed exactly. One
Int8 midpoint differed by one unit. For the column [63, 5, 49, 36]
and quadratic endpoint zoom to five samples, mirror-boundary spline
coefficients satisfy 6(c₀+c₃)+2(c₁+c₂)=792 and (c₀+c₃)+7(c₁+c₂)=432.
Thus (c₁+c₂)/2 = 22.5. SciPy evaluated 22.499999999999996 and gave
22. ChunkProcessing gave 23, consistent with the half-away rule. The
regression checks both signs. Coefficient rounding close to half ties
remains relevant for other inputs.

## Matched extensions · 20 December 2026

Compared the original qim3d public functions from `6bebbc4` with
`55068cb` plus this integration and the matched ChunkProcessing
`68b8f10` release build. Both neighbors were clean at the initial
inspection (StackProcessing `36d54f54`). Built from an isolated archive
of the ChunkProcessing commit, excluding later worktree changes.

| Public operation | Speedup over original qim3d | Peak traced MiB, original → integrated |
|---|---:|---:|
| Linear shear X along Z by 4, UInt16 | 4.43× | 55.51 → 1.50 |
| Gaussian YX partial (0, 1, 1) | 2.02× | 3.01 → 3.00 |
| Gaussian XX partial (0, 0, 2) | 2.00× | 3.01 → 3.00 |
| Non-flat erosion | 9.85× | 3.00 → 3.00 |
| Non-flat opening | 3.31× | 6.00 → 3.02 |
| Cubic stretch X by 4 per side | 1.81× | 59.81 → 15.44 |
| Cubic curve warp, X and Y amplitudes 3 and 2 | 1.72× | 87.37 → 33.36 |

Run [benchmark_spatial.py](../scripts/benchmark_spatial.py) with
`--extensions` and the [original modules](CHUNKPROCESSING.md).
Use the same M1, single-worker limits, 64×96×128 input shape and seed
as the preceding release described below. All rows except shear use
normalized Float32. Gaussian σ = 1. Non-flat operations use a dense
3³ kernel with heights 0 through 26 divided by 32. Check the complete
output and one expected ABI call before timing. Require exact UInt16
results and 2e−5 absolute and relative tolerance for Float32. Alternate
call order, discard two warm-ups and compare medians of ten public
calls including allocation and plan construction. Peak allocations
use a separate warm call and tracemalloc. They include NumPy buffers
and exclude untraced native allocations. They do not measure RSS.

Shear now uses only the result and a fixed descriptor. The previous
integrated path used 19.51 MiB on this case. Higher-order splines
still need a Float64 coefficient field. Nearest padding requires
(64+24) × (96+24) × (128+24) doubles here. The curve warp additionally
generates three Float64 coordinate fields. The new floating bounds
scan returned the expected extrema and flags, including a negative
zero in seeded Float32 data. On finite mixed-sign data without negative
zeros the existing NumPy eligibility checks took less than half the time
for both precisions, so they remain in use.

| Overlapping targeted pytest runs | Result |
|---|---|
| Before integration, new matching build | 289 passed |
| Automatic selection with native checks enabled | 308 passed |
| Strict native subset | 211 passed |
| No binding or library configured | 120 passed, 188 skipped |

All 4,384 additional differential cases passed. These included 840
Gaussian derivative calls, 1,680 structured morphology calls, 64 spline
warps and the earlier 1,800 integer geometry comparisons. The new floating
cases used absolute and relative tolerances 2e−5 for Float32 and 1e−10
for Float64. Integer comparisons were exact. The new adapter rejected
the `988ba24` library. Its original matching adapter still executed
maximum and the shear regression, falling back for newer calls in auto
and rejecting them in require. The SciPy-blocked test covers mixed
derivatives, structured erosion and cubic zoom in addition to the earlier
pipeline. See the [remaining requests](CHUNKPROCESSING_REQUIREMENTS.md).

## Whole-volume spatial release · 20 December 2026

Compared unmodified public qim3d functions from `6bebbc4` with
`8a41ebf` plus this integration on `chunkProcessingBackend`. Built
ChunkProcessing `988ba24` in release mode from an isolated archive of the
commit with its matching Python adapter. The two neighboring worktrees
continued changing independently. These results exclude their local edits.

| Public operation | Speedup over original qim3d | Peak traced MiB, original → integrated |
|---|---:|---:|
| Connected components, 6 neighbors | 3.77× | 3.02 → 4.50 |
| Connected components, 18 neighbors | 3.42× | 3.02 → 4.50 |
| Connected components, 26 neighbors | 2.96× | 3.02 → 4.50 |
| All bounding boxes | 2.03× | 0.09 → 0.23 |
| One bounding box, ID 5 | 4.88× | 6.75 → <0.01 |
| Watershed including peaks and flooding | 2.09× | 36.75 → 26.20 |
| Downscale by half, nearest | 1.84× | 0.19 → 0.19 |
| Stretch X by 4 on each side | 3.81× | 39.84 → 1.60 |
| Shear X along Z by 4 | 3.42× | 55.51 → 19.51 |
| Curve warp, X and Y amplitudes 3 and 2 | 2.83× | 67.50 → 19.62 |
| Center twist, 30° around Z | 3.03× | 73.50 → 24.24 |
| Gaussian Z partial, Float32 | 3.24× | 3.01 → 3.10 |
| Gaussian UInt16 → Float32 | 2.09× | 512 bytes line scratch |
| Gaussian UInt16 → Float64 | 1.73× | 1,024 bytes line scratch |

Peak traced allocations include NumPy buffers during one separate warm
call. They exclude untraced native storage and do not measure RSS.
The last two rows give the binding's workspace contract only. Parent
storage for labels adds 1.50 MiB on this input. All boxes need two
Intp tables and slice construction. A single ID avoids two full images,
but the tables still scale with ID. Stretch avoids coordinate fields
on this shape. The measured shear uses explicit coordinates to preserve
linspace arithmetic. Warps benefit from smaller broadcast grids in
qim3d as well as native interpolation. The watershed comparison includes
skipping a redundant unique-value scan on Boolean input and reusing the
distance buffer for negation. Peak selection and flooding still use
scikit-image.

### Protocol and compatibility

Apple M1, macOS arm64, CPython 3.12.16, NumPy 2.5.5, SciPy 1.18.1,
Rust 1.100.1, one worker with the thread limits in the
[reproduction commands](CHUNKPROCESSING.md). Use the
[spatial benchmark](../scripts/benchmark_spatial.py) and the
[array-filter benchmark](../scripts/benchmark_array_filters.py) with
`--mixed`. The latter measured the optimized kernels under strict
selection before automatic dispatch was enabled. Inputs were 64×96×128,
seed 20261220, uniform UInt16 for warps and mixed smoothing, normalized
Float32 for the partial and a Boolean array with 528 separated 5×7×7
objects for segmentation. Gaussian σ = 1. Alternate execution order,
exclude two warm-ups and divide the original median by the integrated
median over ten runs. Time complete public calls with new outputs.
Check all results before timing and require one call to each expected
native symbol, including both EDT and labeling for watershed. Require
exact integer and Boolean results. The partial used absolute and
relative tolerance 2e−5. Mixed smoothing used 1e−6 and 1e−10 for
Float32 and Float64 respectively.

| Overlapping targeted pytest runs | Result |
|---|---|
| Original public baseline before edits | 79 passed |
| Automatic selection with opt-in native tests | 289 passed |
| Strict subset including native checks | 192 passed |
| No binding or library configured | 120 passed, 169 skipped |

The new adapter paired with the older `b4f0f3e` library was rejected
before dispatch. The matched older pair still ran maximum. It used the
reference path in auto for unsupported new requests and rejected them
in require mode. The fresh-interpreter check blocks SciPy for eligible filters, morphology,
component labels, boxes, EDT and zoom. OME-Zarr graph construction made
zero native calls, followed by one per dense block on execution. The
[segmentation workflow](CHUNKPROCESSING_REQUIREMENTS.md#p1-segmentation-workflow)
gave the same threshold 13775, 568 foreground voxels, two objects and
identical boxes on both paths. Otsu estimation still uses scikit-image.

A separate integer sweep against original qim3d warps and the corresponding
ndimage zoom and rotation calls matched all 1,800 outputs across ten
shapes, UInt8, UInt16 and Int16. It covered both zoom conventions, order
0 and 1 warps and linear rotations. Another 1,350 endpoint comparisons
matched for UInt16 ramps of widths 2–26 resized to widths 1–27 at both
orders. These are local results. Keep SciPy available for unsupported
requests, including splines, exceptional filter inputs and strided views.
The following sections record earlier snapshots.

## Dense rectangles, integer Sobel and tensors · 20 December 2026

Compared the public calls in unmodified qim3d 1.7.0 (`6bebbc4`) with
`5671d72` plus this change using `QIM3D_BACKEND=require` and an isolated
release build of ChunkProcessing `b4f0f3e`. All 17 filter and morphology
outputs matched exactly on these inputs. The tensor comparison uses
the numerical checks below. Each measured route entered the expected
native symbol exactly once in a separate validation call.

| Operation | Speedup over original qim3d |
|---|---:|
| Maximum 5³ | 2.73× |
| Maximum 6³ | 2.69× |
| Maximum 7³ | 2.76× |
| Maximum 9³ | 2.68× |
| Opening 7³ | 2.34× |
| Sobel UInt16 | 1.22× |
| Sobel Float32 | 1.37× |
| Structure tensor, default options | 0.66× |

**Automatic selection** now includes dense rectangles on the current
binding. Large UInt16 boxes used at most 1,536 bytes of line scratch on
the 64×96×128 input. The older 125-entry cutoff remains only for legacy
adapters. Integer Sobel writes directly into the promoted result with
no directional volumes. The local SciPy 1.18.1 build saturated 32-bit
directional stores. It wrapped 8-bit and 16-bit directions.

**Structure tensor** remains opt-in via `QIM3D_BACKEND=require`. The
native sampled method took longer but reduced peak traced allocations
from 38.53 to 15.99 MiB on a 48×64×96 Float64 input. This measures a
separate warm call with tracemalloc, including NumPy buffers. It excludes
private native allocations and does not measure process RSS. Output
arrays account for 13.5 MiB. Both public calls used σ = 1, ρ = 6,
seeded noise and the smallest eigenvector. The reference package was
structure-tensor 0.3.4. Every eigenvalue passed absolute and relative
tolerances of 1e-10. The absolute dot product of each vector pair
was within 1e-7 of one. Constant inputs without noise can produce
different bases or NaNs. See the [analysis contract](CHUNKPROCESSING.md#gaussian-derivatives-and-structure-tensors).

[Raw timing data](chunkprocessing-analysis.csv) include these 18 cases
under `b4f0f3e` and an additional run under `spatial-preview`.
The [script](../scripts/benchmark_array_filters.py) uses the machine,
seed, single-worker limits, filter inputs and paired timing method
described in the earlier run below. The tensor input is the next
standard normal Float64 draw after the two filter inputs. Each call
allocates new output. Exclude two warm-up rounds and divide the original
median by the native median over ten alternating rounds. See
[reproduction commands](CHUNKPROCESSING.md#local-reproduction-and-status).

### Mixed Gaussian preview

The subsequent uncommitted spatial working tree based on `b4f0f3e`
added direct mixed Gaussian passes. The second release build used
an isolated snapshot of that tree. Its Python `_native.py` SHA-256 was
`f4461bc9234d9351895d49f934f7a0069245b09e54dc6c2331e3365fdaacde85`.
The neighboring checkout continued to change during testing.

| Gaussian, σ = 1 | Speedup over original qim3d | Pixel scratch |
|---|---:|---:|
| UInt16 → Float32 | 0.39× | 512 bytes |
| UInt16 → Float64 | 0.42× | 1,024 bytes |

The same paired protocol with `--mixed` compared both full floating
outputs to original qim3d at absolute and relative tolerances 1e-6 and
1e-10 respectively. The line kernels preserve fractional values without
a cast volume. These timings favor the original path in auto. Require
mode uses the new kernel if present and rejects the unsupported pair
before allocating output on the earlier release.

### Verification with the analysis binding

| Targeted run | Result |
|---|---|
| Filters, morphology, operations and tensor tests with native checks enabled | 210 passed on each build |
| Strict native and existing public tests on the spatial preview | 171 passed |
| Original backend, existing public tests | 21 passed |
| No adapter or library configured | 61 passed, 149 skipped |

These runs overlap. The mixed Gaussian tests assert rejection on the
earlier adapter and native execution on the preview. All used `--confcutdir=tests/filters` to skip the
unrelated dataset fixture that requires nibabel. A separate local sweep
passed 6,330 exact full-output comparisons with SciPy for integer Sobel,
extrema and 3D morphology. It covered nine dtypes across the sweep,
five boundary modes, shifted origins, singleton dimensions and supports
larger than the image. A matched older binding retained its supported
subset. The new adapter rejected an old library at load time.

## Whole-array filters and morphology · 20 December 2026

Speedup is the median time of **unmodified qim3d 1.7.0** (`6bebbc4`)
divided by the median time of qim3d `af59c52` plus this change with
`QIM3D_BACKEND=require`. Both public calls allocate a fresh result.
All 16 complete outputs matched exactly on these inputs. The benchmark
checks one real ABI call for each case before timing. Eligibility checks,
footprint preparation, Python dispatch and temporary allocations are
included in each timed call.

| Operation | Speedup | Native pixel scratch |
|---|---:|---:|
| Median 2³ | 1.34× | 16 bytes |
| Maximum, seven-point cross | 37.59× | 0 |
| Opening, seven-point cross | 36.38× | 72 KiB |
| Gaussian reflect | 2.67× | 48 KiB |
| Gaussian nearest | 2.65× | 48 KiB |
| Gaussian constant zero | 2.79× | 48 KiB |
| Gaussian mirror | 2.31× | 48 KiB |
| Gaussian wrap | 2.39× | 48 KiB |
| Sobel magnitude | 1.36× | 0 |
| Background estimate, dark, radius 3 | 9.83× | 168 KiB |
| Opening 3³ | 7.51× | 72 KiB |
| Opening 7³ | 0.40× | 168 KiB |
| Maximum 5³ | 1.44× | 0 |
| Maximum 6³ | 0.77× | 0 |
| Maximum 7³ | 0.46× | 0 |
| Maximum 9³ | 0.20× | 0 |

**Historical decision.** This earlier build enumerated offsets for full
rectangles. Its 125-entry cutoff applied to dense extrema and grayscale
operations in auto. The 7³ and 9³ measurements above forced Rust.
The separable implementation supersedes this cutoff on current builds.

The scratch column counts typed workspace from the adapter contract.
Each XY plane is 24 KiB for UInt16. Exclude output (1.5 MiB for UInt16,
3 MiB for Float32), offsets, tap storage and metadata. These are workspace
sizes, not process RSS. Separate tracemalloc tests limit additional
Python and NumPy allocations to expected buffers plus 64 KiB. They
cannot detect private Rust allocations.

[Reproduce](CHUNKPROCESSING.md#local-reproduction-and-status) with
[the paired script](../scripts/benchmark_array_filters.py).
[Raw measurements](chunkprocessing-array-filters.csv) give two warm-up
rounds and ten measured rounds in microseconds, alternating order in
one process. Use read-only 64×96×128 UInt16 values from
`default_rng(20261220).integers(65536, size=shape, dtype="u2")`, then
standard normal Float32 from the same generator for Sobel. Gaussian
σ = 1. The machine was an Apple M1, macOS arm64, CPython 3.12.16,
NumPy 2.5.5, SciPy 1.18.1, Rust 1.100.1, single worker with numerical
thread limits set to one. The isolated release build and matching
adapter include **uncommitted changes** on ChunkProcessing `81f978d`.
The SHA-256 of `bindings/python/_native.py` was
`dd155a15c1f2a486baa255e7ed9bb653bce58a6193b6b75e00dc34841fc153b0`.

### Verification of the whole-array integration

| Targeted pytest run | Result |
|---|---|
| Filters, morphology and test_operations.py, native tests enabled | 155 passed |
| Strict native suite plus existing filter, morphology and operation tests | 121 passed |
| Original backend, existing filter, morphology and operation tests | 18 passed |
| No adapter or library on the path | 52 passed, 103 native tests skipped |

Runs overlap. Used `--confcutdir=tests/filters` to omit the unrelated
root dataset fixture, which imports unavailable nibabel. The suite
checks execution with SciPy blocked, stale adapters, pointer identity,
output reuse, partial native writes, mutation of footprints and the
background removal pipeline. A separate local sweep passed 3,720
full-output comparisons with SciPy across five modes and nine scalar
types, including asymmetric supports, singleton axes and Gaussian axis
selection. It used the [numerical rules](CHUNKPROCESSING.md#whole-array-selection).
A sign-bit probe found different negative-zero exterior votes on Float32
at size two. Such constants now use the reference path.

## Automatic selection and floating-point filters · 20 December 2026

The default configuration used the native backend for all 16 cases below.
Each number is the median time of **unmodified qim3d 1.7.0** (`6bebbc4`)
divided by the median time of `b8a39d1` plus this change. The release
library and Python adapter came from the same isolated ChunkProcessing
snapshot (`4df8344`). Both public calls allocated fresh results.

| Shape | Type | Maximum | Minimum | Gaussian | Median | Float checks alone |
|---|---|---:|---:|---:|---:|---:|
| 256×512 | Float32 | 6.74× | 6.84× | 3.25× | 1.34× | 0.022–0.034 ms |
| 256×512 | Float64 | 5.56× | 5.57× | 3.24× | 1.30× | 0.041–0.044 ms |
| 64×96×128 | Float32 | 7.81× | 7.83× | 3.60× | 2.19× | 0.116–0.120 ms |
| 64×96×128 | Float64 | 5.10× | 5.29× | 2.97× | 2.14× | 0.234–0.256 ms |

The speedups include all eligibility checks. The final column measures
the same reductions separately, with ten calls per round. Inputs were
read-only C-order arrays from `default_rng(20261219).uniform(-1, 1, shape)`
cast to each dtype. Use size 3 or σ = 1, default reflection and one call
per measured route per round. The paired benchmark's `sample` helper
alternated the order of original, default and checks over 12 rounds in
one process, excluding the first two. System load varied. These are local
measurements on Apple M1, macOS arm64, CPython 3.12.16, NumPy 2.5.5,
SciPy 1.18.1 and Rust 1.100.1 with single-thread settings.
[Raw timings including warm-ups](chunkprocessing-float.csv).

Verified one expected native call outside timing and compared all pixels
before and after timing. Rank filters matched exactly. Gaussian passed
the [floating tolerances](CHUNKPROCESSING.md#whole-array-selection).
All 101 filter tests passed with the default selection and native tests
enabled. The 61 native tests and eight existing filter tests passed with
`require` selected, including an isolated pipeline with SciPy blocked.
The eight existing tests also passed with `original`. Without the library,
40 passed and 61 native tests skipped. Used `--confcutdir=tests/filters`
because the project-wide fixtures import nibabel, absent in this environment.

## Boundary and rounding checks · 20 December 2026

Tested ChunkProcessing `68f9e20` with qim3d `7a80fbe` plus this change
on macOS arm64, NumPy 2.5.5 and SciPy 1.18.1. The earlier speed tables
below describe their original pins.

* Median matched SciPy exactly in 140 comparisons across bool and the six
  integer types, sides 1, 3, 5 and 7, and shapes 2×2×2, 3×4×7 and 1×3×7.
  We tested reflection everywhere and zero padding on the first two
  shapes. ChunkProcessing's `benchmarks/MEDIAN.md` reports 182.99 ms
  for reflection versus 167.76 ms for zero on 64×96×128 UInt16 at size
  3 on M1. Both use 54 bytes of sample scratch. qim3d explicitly selects
  reflection by default to preserve edge values.
* The fused Gaussian matched the updated native singleton fixture,
  including 255 at σ = 3 where SciPy returned 254. For each of six
  integer types we tested independent singletons at the type minimum,
  7, 111 and the type maximum, with σ = 0.01 through 5 in steps of
  0.01. Of 12,000 comparisons, 496 differed from SciPy. The largest
  absolute difference was three intensity levels after three passes.
  This sweep deliberately stresses truncation on constant inputs.
  It does not estimate the frequency of differences in real images.

## Optimized Gaussian · 20 December 2026

**2.65× median speedup over unmodified qim3d 1.7.0** for
`filters.gaussian(volume, 1.0)` on a 64×96×128 UInt16 volume.
This compares `6bebbc4` with qim3d `cd3c344` in `require` mode using the
optimized ChunkProcessing release build `0ec7362`. Both calls allocated
fresh outputs. Every comparison matched exactly in shape, dtype and
values before and after timing. We verified one native Gaussian call
outside timing in each process.

| Process | Original qim3d (ms) | Updated qim3d (ms) | Speedup |
|---|---:|---:|---:|
| 1 | 22.898 | 6.933 | 3.30× |
| 2 | 20.440 | 7.563 | 2.70× |
| 3 | 17.425 | 6.694 | 2.60× |
| 4 | 17.535 | 6.655 | 2.63× |
| 5 | 17.545 | 6.621 | 2.65× |
| 6 | 17.495 | 6.636 | 2.64× |
| 7 | 18.066 | 6.825 | 2.65× |

The first two processes repeated the [five-filter benchmark](CHUNKPROCESSING.md#local-reproduction-and-status)
below. A 174 ms original call in the first process prompted five additional
Gaussian-only runs using the same input, settings and timing loop. We
retained all seven runs. Each ratio divides the two unrounded process
medians after two warm-ups and ten measured calls per route, alternating
order. The headline is the median of those seven ratios. The five
Gaussian-only runs gave 2.60–2.65×. [Raw timings](chunkprocessing-gaussian.csv)
include warm-ups.

All 37 strict native filter tests passed. A further 288 comparisons with
original qim3d matched exactly across the six integer dtypes, shapes
3×5×W for W in {1, 7, 63, 64, 65, 127, 128, 129}, radii 0, 1, 4, 9,
10 and 16 and σ = max(0.5, radius/4). Timing conclusions apply only
to the UInt16 workload above on this Apple M1.

## Generic scalar binding · 20 December 2026

Two paired runs compared **unmodified qim3d 1.7.0** (`6bebbc4`) with
`1625ff3` plus this integration using ChunkProcessing `34aff6c` in
`require` mode. Each speedup is original median divided by native median
in the same process. Every output matched exactly in shape, dtype and
values before and after timing. We verified one native call per operation
outside timing.

| Filter | Original / native ms, run 1 | Speedup | Original / native ms, run 2 | Speedup |
|---|---:|---:|---:|---:|
| Maximum, size 3 | 30.993 / 0.781 | 39.70× | 30.899 / 0.787 | 39.27× |
| Minimum, size 3 | 31.105 / 0.819 | 37.99× | 31.065 / 0.794 | 39.12× |
| Median, size 3 | 445.773 / 184.044 | 2.42× | 617.048 / 221.391 | 2.79× |
| Gaussian, σ = 1 | 17.441 / 14.964 | 1.17× | 25.382 / 22.801 | 1.11× |
| Threshold, level 32767 | 0.0366 / 0.0416 | 0.88× | 0.0418 / 0.0495 | 0.84× |

Use extrema first. Retain NumPy for standalone threshold when speed
matters. Gaussian gains were small and require target-specific numerical
checks. These measurements cover **one UInt16 shape on one machine**.
They establish no speedup for other dtypes or concurrent workloads.

* Apple M1, macOS arm64, CPython 3.12.16, NumPy 2.5.5, SciPy 1.18.1,
  Rust 1.100.1 release. One caller, single-thread kernels and thread limits
  set to one. System load varied. Each run alternated order over 12 rounds,
  discarding two warm-ups. Median of ten per-call means, 50 calls per
  threshold round and one per other round. Imports, library loading and
  threshold construction excluded. The first process also exercised the
  benchmark routes on small arrays before the comparison.
* Same read-only C-order 64×96×128 input per pair, full-range UInt16
  generated by `default_rng(20261219)` with the first three values set to
  0, 32767 and 65535. Fresh results with default reflected spatial modes.
  [Raw rounds including warm-ups](chunkprocessing-scalar.csv) and
  [reproduction instructions](CHUNKPROCESSING.md#local-reproduction-and-status).
* A separate maximum no-op control with a reused destination at this
  shape measured 1.00 µs for ctypes alone, 5.35 µs through the generic
  binding and 10.17 µs through qim3d, including validation. The current
  `CDLL` binding releases the GIL. In a separate paired check of the
  generic and UInt16-specific upstream wrappers, median times were
  751.02 and 751.11 µs for maximum, 39.61 and 39.33 µs for threshold
  (20 rounds after three warm-ups, 12 calls each, reused outputs).
  A second dtype switch in qim3d has little justification.
* The direct binding probe checked one expected ABI entry and borrowed
  addresses for 61 operation/dtype combinations across seven whole-array
  functions. This checks routing only. The integrated tests verify exact
  integer and Boolean results and float thresholds. A separate single-axis
  Gaussian sweep over 500 sigmas per integer dtype found no mismatches
  on this build. See the [numerical exceptions](CHUNKPROCESSING_REQUIREMENTS.md#decisions-requested-from-chunkprocessing).
* Filter tests used `--confcutdir=tests/filters` to isolate the suite
  from the unavailable project-wide nibabel dependency. Automatic mode
  passed 73 tests, strict mode passed all 37 native tests. Without the
  adapter, 36 passed and 37 native tests skipped. Allocation checks cover
  Python-tracked buffers, including two XY planes for Gaussian. Native
  peak RSS was not remeasured for this paired run.

## Historical batched maximum · 20 December 2026

For a centered 3×3×3 UInt16 maximum, the public qim3d call was **7.44× to
85.36× faster than unmodified qim3d** on this Apple M1. Each supported
volume now takes one native call, independent of depth.

### Speedup over original qim3d

Both versions run `filters.maximum(a, 3)` with a fresh result. Speedup
divides the original time by the batched time using unrounded medians.

| Z×Y×X | Original qim3d (ms) | Batched qim3d (ms) | Speedup |
|---|---:|---:|---:|
| 32×64×64 | 4.492 | 0.206 | 21.79× |
| 64×96×128 | 18.920 | 0.525 | 36.06× |
| 31×65×97 | 4.043 | 0.159 | 25.38× |
| 128×256×256 | 228.113 | 4.154 | 54.92× |
| 256×512×512 | 2135.305 | 25.015 | 85.36× |
| 512×16×16 | 3.186 | 0.428 | 7.44× |

### Python call overhead

With a reused destination, the median across shapes was **5.60 µs** through
qim3d, **2.80 µs** through the adapter alone and **0.59 µs** through ctypes
with arguments prepared. Each figure includes the layers below it. The
controls use compiled C functions with the actual ABI signatures returning
success immediately. This includes argument marshalling and a small timing
loop cost. It excludes result allocation, Rust validation and filtering.

All times below are µs per volume with a supplied output. The last column
estimates overhead as the qim3d no-op time divided by the real batched time.
The plane control uses ChunkProcessing's reference loop, including rolling
descriptors and Z calls, without the qim3d wrapper.

| Z×Y×X | Plane loop no-op | Batched qim3d no-op | Real plane loop | Real batched qim3d | Estimated share |
|---|---:|---:|---:|---:|---:|
| 32×64×64 | 62.29 | 5.59 | 422.71 | 201.60 | 2.77% |
| 64×96×128 | 123.30 | 5.61 | 955.10 | 494.69 | 1.13% |
| 31×65×97 | 60.01 | 5.59 | 320.38 | 158.46 | 3.53% |
| 128×256×256 | 246.05 | 5.58 | 5991.62 | 3851.52 | 0.14% |
| 256×512×512 | 518.49 | 6.03 | 35973.35 | 26898.56 | 0.02% |
| 512×16×16 | 1051.73 | 5.96 | 1883.10 | 424.58 | 1.40% |

The two 131,072-voxel volumes illustrate the effect of depth. Going from
32 to 512 planes increased the loop overhead from 62 to 1052 µs while
batched dispatch stayed near 6 µs. The real kernels also differ in how they
access neighbors, so call overhead explains only part of the time saved.
That release used PyDLL and held the GIL for the full batch. Releasing it
safely is worth testing for concurrent workloads. These runs measure one
caller only.

### Verification and protocol

* Original filters from `6bebbc4` (qim3d 1.7.0) versus `5eea56b` plus this
  integration with `QIM3D_BACKEND=require` and ChunkProcessing `75ed471`.
  Both native paths use the same release library. Each shape uses the same
  read-only C-order UInt16 data across routes, seeded with 20261219.
* Checked every output element, shape and dtype against original qim3d
  before and after timing. Verified ABI counts outside timing. The native
  tests check source and destination addresses, pipeline reuse, failure
  after a partial write and uneven slabs with borrowed halos.
* Filter tests passed with automatic selection (51) and separately with
  strict native selection (21). Without the adapter, 30 passed and 21
  opt-in tests skipped. Used `--confcutdir=tests/filters` to isolate these
  tests from the unavailable project-wide nibabel dependency.
* Apple M1, 16 GiB, macOS 26.7.4 arm64, CPython 3.12.16, NumPy 2.5.5,
  SciPy 1.18.1, Rust 1.100.1 release. Single-threaded kernels, thread
  limits set to one. System load uncontrolled.
* Three successive Python processes, each alternating route order across
  12 rounds per group. Discard two warm-ups. Report the median of the
  three process medians, each based on ten per-call means. Each round
  uses one real filter per route, 2,000 raw ctypes calls, 1,000 calls
  per batched Python control and `max(1, 2000 // Z)` plane loops.

[Raw measurements](chunkprocessing-maximum-calls.csv) ·
The legacy plane comparison used the script at qim3d `1625ff3`.

## Previous plane implementation · 19 December 2026

The following measurements and call counts refer to the earlier
`d34fbdd` adapter. The batched experiment above supersedes its maximum
timings. Threshold and correlation were outside this rerun.

### Speedup over unmodified qim3d 1.7.0

The comparison uses the original filters from `6bebbc4` and the public
qim3d calls at `8a6a44d` with ChunkProcessing `d34fbdd` required. Each
call allocates a new output. Speedup is the original median divided by
the native median. Values below 1× mean the original was faster.

| Z×Y×X | Threshold original / native (ms) | Threshold speedup | Maximum original / native (ms) | Maximum speedup |
|---|---:|---:|---:|---:|
| 32×64×64 | 0.005162 / 0.009177 | 0.56× | 3.299 / 0.3265 | 10.10× |
| 64×96×128 | 0.0259 / 0.02962 | 0.87× | 19.59 / 1.029 | 19.04× |
| 31×65×97 | 0.00716 / 0.01113 | 0.64× | 4.163 / 0.3365 | 12.37× |
| 128×256×256 | 0.4904 / 0.4718 | 1.04× | 236.6 / 6.522 | 36.28× |
| 256×512×512 | 3.747 / 4.2 | 0.89× | 2134 / 35.04 | 60.89× |

[Paired measurements](chunkprocessing-speedup.csv) use the same read-only
UInt16 input for both versions within one process. The original filter
module retrieved with `git show 6bebbc4:qim3d/filters/_common_filter_methods.py`
matched the installed 1.7.0 file byte for byte. It has no backend selection
overhead. Both Threshold objects and the release library were loaded before
timing. For each shape, alternate the order of the two versions across
12 rounds. Discard two warm-up rounds, then take the median of ten
per-call times. Use one maximum per round per version and
`max(1, 32000000 // volume.size)` threshold calls to stabilize short
measurements. Compare complete outputs before and after timing and check
native call counts and canonical Boolean bytes outside the timer.

[Specification, pins and commands](CHUNKPROCESSING.md) ·
[Measurements including individual calls](chunkprocessing-results.csv) ·
[Requested binding work](CHUNKPROCESSING_REQUIREMENTS.md)

### Compatibility

The Python adapter and C ABI v1 remain compatible. The release library
exported all four expected symbols. Strict dispatch verified one call
per threshold and one per output plane for maximum. The Python wrapper
and Rust release came from the same revision. Further development in the
neighboring checkout was excluded from the paired comparison.

All 49 filter tests passed with auto selection and opt-in checks. The
20 native tests also passed separately, as did the five upstream Python
binding checks. The original filter examples mostly use 2D floating data
and exercise fallback under auto. Native tests spy on ABI calls, verify
byte and plane addresses, check both shared fixtures and compare with
independent NumPy/SciPy calls. Simulated status 3 after writing plane zero
propagated without retry. Tests also cover output guards and identity,
aliases on fallback, Dask seam behavior and repeated pipeline saves.

Used a temporary filter environment with pytest 9.1.1 and this checkout
first on the Python path. Filter tests used `--confcutdir=tests/filters`
because the repository-wide fixture
imports the unrelated I/O stack (nibabel absent). No full qim3d suite,
notebooks, installed-wheel matrix, parallel application or beyond-RAM run.

### Protocol

Apple M1, eight cores, 16 GiB, macOS 26.7.4 arm64, CPython 3.12.16,
NumPy 2.5.5, SciPy 1.18.1, scikit-image 0.26.0, Dask 2026.11.0,
dask-image 2026.5.0. Rust 1.100.1, locked Cargo release without custom
CPU flags. The optimized library loaded successfully despite a debug
symbol stripping warning from rust-objcopy (libLLVM lookup).

[Benchmark driver](../scripts/benchmark_chunkprocessing.py) uses one
application thread, sequential fresh processes, no Dask and no worker
pool in Rust. OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS,
VECLIB_MAXIMUM_THREADS and NUMEXPR_NUM_THREADS were 1. Runtime helper
threads and system load were uncontrolled. All routes imported the same
filter stack (median 1,201 ms). Loading the optional adapter and library
separately added a median 4.00 ms, range 2.99–6.08 ms. First calls below
exclude both costs.

Seed 20261219 per shape, full-range C-order UInt16 with the first three
samples set to 0, 32767 and 65535. Compare strict >32767 and centered
reflected size 3. Inputs are read-only. Exclude generation, object
construction, destination pre-touch for reuse, and validation. For the
separate fresh-process measurements, time ten
calls, releasing each new output between calls. Warm is the sum of calls
two and three. Steady is the median of the final seven. No trimming.
Throughput counts final voxels once. Each case must pass a separate
full-output comparison before
emitting a row. Check reuse identity in the timed loop and count ABI
entries on an untimed verification call. The native qim3d rows require
Rust. Integer and Boolean comparisons were exact across all cases.

#### Supplementary fresh-process measurements

The controls below use `QIM3D_BACKEND=original` on the integration branch,
including the selection check. Use the paired table above for speedups
over the unmodified release. Paired values below give original mode /
require mode in milliseconds unless marked otherwise. Warm is the sum
of two calls. Peak is process high-water RSS through the timed calls.

##### Maximum with a new result

| Z×Y×X | First | Warm | Steady | Mvox/s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| 32×64×64 | 3.498 / 0.4435 | 6.82 / 0.7441 | 3.358 / 0.349 | 39 / 376 | 87.0 / 87.3 |
| 64×96×128 | 21.08 / 1.344 | 38.24 / 2.236 | 18.91 / 1.07 | 42 / 735 | 89.5 / 89.6 |
| 31×65×97 | 4.935 / 0.4792 | 9.175 / 0.7649 | 4.181 / 0.378 | 47 / 517 | 87.2 / 87.2 |
| 128×256×256 | 231.2 / 7.859 | 463 / 12.51 | 229.3 / 6.218 | 37 / 1349 | 118.9 / 118.8 |
| 256×512×512 | 2042 / 45.86 | 4109 / 72.9 | 2081 / 35.1 | 32 / 1912 | 342.9 / 342.8 |

##### Maximum reusing a matching output

Steady milliseconds. The descriptor probe is a separate median of 25
adapter invocations replacing the ctypes function with a Python no-op.
It includes validation, address calculations, table construction and
Python loop overhead. It excludes ctypes marshalling and Rust validation.

| Shape | SciPy | Original mode | Require | Adapter | Calls | Descriptor probe |
|---|---:|---:|---:|---:|---:|---:|
| 32×64×64 | 3.42 | 3.346 | 0.368 | 0.3438 | 32 | 0.04067 |
| 64×96×128 | 19.1 | 18.92 | 1.03 | 1.117 | 64 | 0.07542 |
| 31×65×97 | 4.089 | 4.148 | 0.3859 | 0.3492 | 31 | 0.03988 |
| 128×256×256 | 228.6 | 229.7 | 6.395 | 6.187 | 128 | 0.1464 |
| 256×512×512 | 2110 | 2091 | 37.42 | 35.4 | 256 | 0.2973 |
| 512×16×16 | 3.204 | 3.192 | 1.825 | 1.855 | 512 | 0.6027 |

##### Threshold with a new Boolean result

| Z×Y×X | First | Warm | Steady | Mvox/s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| 32×64×64 | 0.01896 / 0.03683 | 0.01604 / 0.02933 | 0.006459 / 0.00975 | 20293 / 13443 | 87.2 / 87.4 |
| 64×96×128 | 0.04783 / 0.07 | 0.06321 / 0.0795 | 0.03012 / 0.03446 | 26106 / 22823 | 88.0 / 88.2 |
| 31×65×97 | 0.02125 / 0.04754 | 0.02062 / 0.04071 | 0.00875 / 0.01429 | 22338 / 13676 | 87.0 / 87.4 |
| 128×256×256 | 0.9916 / 1.159 | 0.8181 / 0.8983 | 0.4131 / 0.4162 | 20307 / 20155 | 111.0 / 110.9 |
| 256×512×512 | 12.62 / 10.34 | 8.656 / 10.29 | 3.914 / 4.42 | 17146 / 15181 | 279.1 / 279.1 |

The native paths added at most 800 traced bytes above the required
threshold output and 1,444 above maximum. The largest maximum used
128 MiB each for input and output on both routes. The separate warmed
tracemalloc probe covers Python and NumPy allocations on this build.
It cannot measure arbitrary Rust allocations. The pointer tests checked
direct Boolean writes and borrowed planes without assembled halos.

The CSV also retains a private Float32 correlation control. It has no
matching original public qim3d operation and is excluded from the speedup
comparison. Earlier measurements and the original experiment notes are
available at `8a6a44d:docs/CHUNKPROCESSING_RESULTS.md`.
