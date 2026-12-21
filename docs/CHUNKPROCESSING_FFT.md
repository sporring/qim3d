# Integer translation by phase correlation

## Scope and contract

At qim3d `07874bc` there was no production Fourier operation. The new
estimator complements `viz.compare_volumes` and `viz.overlay`. Existing
filters retain their physical boundary rules and typed intermediate
stores. A circular FFT would change those results.

`qim3d.processing.estimate_translation(reference, moving) -> tuple[int, int, int]`
returns the whole-voxel shift to **apply to moving** in Z, Y, X order.
Inputs are two nonempty, equal-shaped 3D real NumPy arrays. Allow Boolean,
integer samples exactly representable in Float64 through ±2⁵³, and
Float16/32/64. They may be read-only or share storage. Reject unsupported
types (including lazy arrays) with TypeError. Reject shape errors,
nonfinite or constant data, unrepresentable spectral magnitudes and
ambiguous peaks with ValueError. Both sources stay unchanged.

Use periodic boundaries. Report each component in
`[-floor(n/2), ceil(n/2)-1]`, including a negative half-period on
even axes. A singleton axis returns zero. This estimates translation
between scans on the same sampling grid with similar contrast. Rotation,
scale, subvoxel shifts, missing overlap and intensity inversion are outside
the model. The caller chooses how to handle newly exposed borders.

```python
import numpy as np
import qim3d

reference = qim3d.examples.bone_128x128x128
moving = np.roll(reference, (3, -4, 5), axis=(0, 1, 2))
shift = qim3d.processing.estimate_translation(reference, moving)
assert shift == (-3, 4, -5)
```

The bundled bone data are UInt8, so this example uses NumPy in automatic
mode. For scans already in dense Float32, the same call can use the native
plan without converting either input.

## Numerical method

Transform each array over all three axes. Discard DC to ignore uniform
brightness offsets. Form `F(reference) * conj(F(moving))` in packed
frequency order. Divide by the larger of each magnitude and a floor
of eight machine epsilons times the largest non-DC magnitude, bounded
below by the smallest normal value. This suppresses the effect of
rounding in bins with little shared energy. Use an inverse real transform
with the original shape. Widths 4 and 5 both have three stored bins.
Choose the largest real correlation. Reject a second peak within
1e−5 of the largest relative to its height. An isolated peak is not
a confidence measure for unrelated images.

## Dispatch and memory

Follow the [selection contract](CHUNKPROCESSING.md#selection-and-failure-policy).
Use NumPy `rfftn` and `irfftn` for the reference. Only plain native-endian,
aligned C-contiguous Float32 arrays with nonnegative strides, no dtype
metadata and each dimension below 2³¹ qualify for the experimental
ChunkProcessing `14dcd12` binding. Use a matched adapter with
`fft_plan(lib, shape, real=True)`. Older adapters lack that factory.
Automatic selection sends memory maps, strided arrays, integer data,
mixed precisions and unavailable bindings to NumPy. NumPy may promote
the spectral dtype or allocate internal copies. Never retry a failed
native plan or transform.
Use one plan per estimate, closed on success or exception. Share one
Float32 workspace sized for the larger of the forward and consuming
inverse calls. Keep plans and buffers local to each estimate.

For shape (D,H,W), allocate two Complex64 spectra of shape
(D,H,floor(W/2)+1). Reuse the second for magnitudes after multiplication
and then as contiguous Float32 storage for the inverse of the first.
Only private spectra can be overwritten. Peak array payload beyond the
inputs is 16 × D × H × (floor(W/2)+1) bytes plus workspace. No converted
input, rolled output, shifted spectrum, padded image or voxel-sized
validity mask. Transform tables and small ufunc buffers are additional.

## Acceptance

Check the sign and axis order with known shifts, impulses, odd and even
shapes, singleton axes, half periods, offset and positive gain. Require
exact integer shifts for unambiguous synthetic cases. Compare small
correlation fields against an independent Float64 transform with absolute
and relative tolerances 1e−5. Test tied peaks, invalid data, read-only
inputs, fallback, strict dispatch, ABI pointers, workspace reuse,
allocation bounds and failure after native entry. Validate complete
results before benchmarking. Compare full public calls including planning
against the NumPy reference since historical qim3d has no such operation.

## Assessment · 21 December 2026

The whole-volume real plan is sufficient for this use. Its forward
transform is unscaled and the inverse divides by the voxel count. The
binding releases the GIL during native execution. One estimate makes
three transform calls, one plan creation and one release. NumPy handles
the spectral product and peak search on both paths. A public wrapper
around raw FFT plans would add storage and lifetime obligations for users
without helping this workflow. The existing filters and the direct SciPy
dependency are unchanged.

The five upstream FFT tests passed against a release build, including
small direct DFT comparisons and the shared layout fixture. In qim3d,
337 existing tests passed before integration. The expanded run passed
362 tests including 22 translation cases and three processing docstrings.
The strict selection suite passed 261 tests. With the optional library
and adapter removed from the environment, 17 processing tests passed
and 22 native cases skipped. These suites overlap.

Both backends also recovered all 175 random periodic shifts across
seven shapes. A separate check used the bundled bone and cement 128³
and fibers 150³ scans prepared as Float32. Each moving volume was
shifted by (3, −4, 5), cropped to the original grid, filled with zeros
at exposed borders and perturbed by Gaussian noise with standard
deviation 2 in the original intensity units. Both paths returned
(−3, 4, −5) in all three cases. These checks cover known translations,
without establishing accuracy on arbitrary scan pairs.

### Measurements

Apple M1, macOS arm64, Python 3.12, NumPy 2.5.5, one worker.
The [benchmark](../scripts/benchmark_translation.py) uses the same
read-only Float32 pair in both modes. It checks the three ABI calls
outside timing and the exact shift on every estimate. Each run alternates
the order, discards two warm-ups after validation and times ten calls
per path, including plan construction, validation and peak search.
Times and corresponding speedups are from the last run. The next column
gives the median speedup across three runs. Paired values list NumPy
first and ChunkProcessing second.

| Z × Y × X | Warm-ups (ms) | Median (ms) | Speedup | Three-run median | Traced peak (MiB) |
|---|---:|---:|---:|---:|---:|
| 7 × 65 × 97 | 2.51, 2.58 / 2.26, 2.45 | 2.63 / 2.26 | 1.16× | 1.18× | 1.19 / 0.41 |
| 32 × 64 × 64 | 2.29, 2.01 / 1.62, 1.49 | 2.03 / 1.59 | 1.27× | 1.35× | 3.61 / 1.10 |
| 64 × 96 × 128 | 13.95, 14.41 / 11.77, 11.68 | 13.98 / 11.97 | 1.17× | 1.17× | 21.33 / 6.17 |
| 128³ | 42.18, 45.33 / 29.94, 29.93 | 44.09 / 32.16 | 1.37× | 1.37× | 56.88 / 16.32 |
| 128 × 256 × 256 | 183.62, 186.98 / 134.07, 132.50 | 185.03 / 132.59 | 1.40× | 1.40× | 225.75 / 64.58 |

Individual ratios ranged from 1.16× to 1.51×. The largest case had
one slower run on both paths (374 / 256 ms). The first run preceded
minor validation, logging and mixed-precision changes. All three used
the same Float32 algorithm. Results may differ on other CPUs or NumPy
versions.

The main benefit was memory. A separate warm call under `tracemalloc`
measured allocations beyond the two inputs. Native allocations can
escape tracing. For the largest case, two fresh macOS processes per
backend also measured `ru_maxrss` immediately before and after the
first estimate on the same inputs. Peak RSS grew by 258.3 MiB in both
NumPy runs and 66.3–66.4 MiB with ChunkProcessing, about 74% less.
Total high-water marks were 370.1–370.3 and 178.5–178.8 MiB respectively.

### Reproduction

Use the [local build steps](CHUNKPROCESSING.md#local-reproduction-and-status)
with both the adapter and release library at `14dcd12`. From the qim3d
root, after setting `CHUNKPROCESSING_LIB` and `PYTHONPATH`, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
QIM3D_TEST_NATIVE=1 python -B -m pytest -q tests/processing/test_translation.py
for run in 1 2 3; do python -B -m scripts.benchmark_translation; done
```
