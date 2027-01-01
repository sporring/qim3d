# ChunkProcessing 0.2.0 candidate acceptance

**No release blocker found for the four macOS ARM64 wheels.**
All native selections matched the previous coverage. The offline suite
passed 809 tests with no failures or skips. This assessment covers one
platform and interpreter. Windows, Linux and Intel macOS were not exercised.

Tested 1 January 2027 on Apple M1, macOS 26.7.4 ARM64, Python 3.12.16,
NumPy 2.5.5 and SciPy 1.18.1. The clean starting point was qim3d
`3bea8306ff33a8662f76398574f2799c743e08bc` on `chunkProcessingBackend`.
The test environment used the locked test dependencies and a local
installation of qim3d 1.7.0. No compiler or ChunkProcessing checkout
was used for execution.

## Candidate identity

[Actions run 52993941936](https://github.com/sporring/ChunkProcessing/actions/runs/52993941936)
produced the supplied feed at
`/Users/jrh630/repositories/ChunkProcessing/target/candidate-e3570b9`.
`REVISION` matched `e3570b9a4da572d00999134f320beba04925045a`.
All 22 entries in `SHA256SUMS` passed. Only the four
`0.2.0-py3-none-macosx_11_0_arm64.whl` files were installed, by explicit
path with `--offline --no-index --no-deps`. All four distributions
reported **0.2.0**. The numerical binding and library both reported
**API revision 11**, with **ABI 3**. The installed dependency check passed.

The paths below are relative to the temporary environment's
`/private/tmp/qim-candidate-e3570b9.Q1VU1LBR/venv/lib/python3.12/site-packages/`.
An isolated Python process outside the checkout verified the package files
against the wheel members, checked that `open_backend()` was cached, and
confirmed qim3d selected the same handles automatically. For each native
handle, macOS `dladdr` resolved a live symbol to the actual installed file.
Its bytes matched the corresponding wheel member.

| Installed module | Loaded library | Library SHA-256 |
|---|---|---|
| `chunkprocessing/__init__.py` | `chunkprocessing/libchunkprocessing_ffi.dylib` | `d95d365f6e0be8d5a014a44bf956bb8523b879cb17ae976b1f02009e6062a126` |
| `chunkprocessing_tiff/__init__.py` | `chunkprocessing_tiff/libchunkprocessing_tiff.dylib` | `086beab3175e474f150932922b3fd636b336d327954c868767a16ca62568b424` |
| `chunkprocessing_zarr/__init__.py` | `chunkprocessing_zarr/libchunkprocessing_zarr.dylib` | `34b62876125349eddbda76051963bba5480f57520079a8c4323abc5379f82c78` |
| `chunkprocessing_hdf5/__init__.py` | `chunkprocessing_hdf5/libchunkprocessing_hdf5.dylib` | `1a03ce63a3694428965a81b11ca39097ef3d4c67d10037a3d5bc3c55897870f2` |

| Wheel | Wheel SHA-256 |
|---|---|
| `chunkprocessing-0.2.0-py3-none-macosx_11_0_arm64.whl` | `29c50c411b98d83f895952b4bf692aeb785af87bd87d4918e475529046edb9b3` |
| `chunkprocessing_tiff-0.2.0-py3-none-macosx_11_0_arm64.whl` | `e58c8cfb971d2ef5fe6a02e7bc3ac8450d93b2b389fc6f2b23e129b37c869933` |
| `chunkprocessing_zarr-0.2.0-py3-none-macosx_11_0_arm64.whl` | `1e57341e449b1696a5d95655cb63cdf3e704b43b6297bf61ff5470874fa1c28f` |
| `chunkprocessing_hdf5-0.2.0-py3-none-macosx_11_0_arm64.whl` | `5cbb6ca622ad66001b1d7e71920ffab2545c12cd505e0bdb99d7e7ef912c7ac4` |

## Verification

The [previous development run](CHUNKPROCESSING_WHEEL.md#v020-development-verification)
used `7942d17`, also at API revision 11. The selections overlap.
The control leaves the native instrumentation switches unset. Individual
tests that exercise selection and fallback still set their own modes.

| Selection | Passed | Failed | Skipped | Previous result |
|---|---:|---:|---:|---|
| Numerical, require | 448 | 0 | 0 | 448 passed |
| Numerical, auto | 448 | 0 | 0 | 448 passed |
| Numerical plus package checks, require | 467 | 0 | 0 | 467 passed |
| Numerical plus I/O, auto | 591 | 0 | 0 | 591 passed |
| Numerical, original control | 124 | 0 | 324 | 124 passed, 324 skipped without the binding |
| I/O, original control | 79 | 0 | 64 | Additional control |
| Direct SciPy imports blocked, auto | 134 | 0 | 0 | 134 passed |
| Direct SciPy imports blocked, require | 134 | 0 | 0 | 134 passed |
| Broader offline suite, default auto | 809 | 0 | 0 | 759 passed at API revision 2 |

The original control passed 203 tests. All 388 skips were explicit
opt-ins for native code, covering 324 numerical, 32 TIFF, 17 Zarr
and 15 HDF5 cases. All ran in the enabled selections. The 143 I/O
passes include discovery, native and host interoperability, and round
trips. The numerical selection covers YX, singleton and general ZYX
inputs, typed destinations, alias rejection, boundaries, Gaussian
rounding, Boolean and packed masks, tensor direction and order, FFTs
and translation.

The broader selection uses the same server and DOI module exclusions as
the earlier four-wheel run. The increase of 50 tests matches 46 additional
numerical cases since API revision 2 and four additional package checks.

## Numerical comparison and fallback

The previous local 0.2.0.dev1 numerical wheel was installed separately
with the same interpreter and dependencies. Its native SHA-256 matched
the recorded development baseline. Each environment used its own bundled
library. The candidate wrapper now passes planar label dimensions with X
contiguous. It keeps the existing EDT convention. No qim3d adapter,
public signature, boundary default or backend policy change was required.

All **1,095** baseline comparisons matched. Arrays were compared by
shape, dtype and SHA-256 of their complete contents, including signed
zeros and NaN bits. Counts and bounding boxes were compared as values.

- 384 label maps covered connectivity 1 and 2, uniform, checkerboard
  and seeded random inputs, six dtypes, narrow images and singleton Z.
  All counts and label maps also agreed with SciPy.
- 540 median and compound morphology cases matched independent vote
  calculations across five boundaries and 7, 33, 127, 128, 129 and 130
  active offsets. The same 36 reflected cases on 2 × 3 × 7 arrays with
  oversized footprints differed from SciPy in both versions.
- 25 Gaussian checks covered pass order, integer truncation and support.
  Another 60 covered exceptional floating inputs across six operations.
  Eight tensor arrays covered both floating precisions and odd/even shapes.
- 78 results covered 13 operations on six 3D shapes, including integer
  thresholding, derivatives, exact EDT, splines and FFT phase correlation.

In a separate negative test, a nonexistent override and the TIFF library
used as an incompatible numerical override both failed before writes in
`require`. In `auto`, the SciPy implementation ran exactly once and
returned the caller's destination. Clearing the override restored native
dispatch in the same process. `original` did not import ChunkProcessing
for the control call. The wheel suite also exercises missing assets,
incorrect ABI, insufficient API revision, missing exports and execution
errors after dispatch. Normal tests had no library overrides or `PYTHONPATH`.

## Performance and memory

Treat timing as provisional. StackProcessing was active in the background
and the host load varied. The two qim3d environments ran **sequentially**
after correctness testing. Eight pairs of fresh processes alternated which
wheel ran first. All used required-native mode, one worker and the same
inputs. Every timed batch matched the warmed output, and all 15 result
hashes agreed across the two versions.

The clearest change was planar labeling. The candidate was faster in all
eight pairs for the random 96 × 128 mask and both uniform 128 × 128 masks.
Median paired speedups over the development wheel were **2.03×**, **2.29×**
and **1.72×** respectively. On 8 × 8 masks the ranges overlap.
A separate run of [the planar benchmark](../scripts/benchmark_planar.py)
measured 299 µs for the candidate and 324 µs for original qim3d on the
random mask. Those ranges also overlap.

There was no reproducible slowdown. For example, the independent medians
suggest an 8% increase in 3D Gaussian time, but the median within-pair
speed ratio was 0.998×, with both faster and slower runs. Retest on an
idle host before changing dispatch. Median peak process RSS was **69.6 MiB**
for each wheel. Development runs ranged from 69.2 to 70.2 MiB and candidate
runs from 69.4 to 69.8 MiB. The largest increase in per-call traced peaks
was 48 bytes. There was no indication of an extra image-sized allocation.

Each timing gives the median and range of eight process medians in µs.
Each process used two warm-ups and nine timed batches. The win count
compares paired elapsed times. Peak columns give the highest bytes
reported by `tracemalloc` for one additional call with its result live.
These include newly allocated outputs and omit untracked native storage.
Process RSS was measured separately with macOS `getrusage` over the
complete panel, including imports and validation.

| Operation | Dev µs | Candidate µs | Candidate faster | Dev peak B | Candidate peak B |
|---|---:|---:|---:|---:|---:|
| YX maximum | 38.6 (37.8–72.4) | 38.3 (38.0–49.9) | 5/8 | 1,592 | 1,592 |
| YX Gaussian | 91.4 (90.7–169.7) | 92.9 (90.3–124.1) | 5/8 | 51,289 | 51,337 |
| YX median | 1,393.0 (1,374.6–2,261.6) | 1,399.0 (1,381.2–2,132.0) | 5/8 | 2,106 | 2,106 |
| YX Sobel | 85.2 (84.4–131.2) | 85.0 (84.6–132.0) | 5/8 | 50,223 | 50,223 |
| YX EDT | 518.0 (504.2–793.2) | 511.9 (500.3–786.4) | 4/8 | 102,605 | 102,605 |
| YX labels, random | 255.7 (250.9–338.0) | 131.0 (117.2–205.6) | 8/8 | 75,515 | 75,515 |
| 8² labels, all 0 | 21.6 (21.1–27.8) | 21.0 (20.8–31.8) | 6/8 | 1,987 | 1,987 |
| 8² labels, all 1 | 21.3 (21.0–28.0) | 21.0 (20.9–31.6) | 4/8 | 1,987 | 1,987 |
| 32² labels, all 0 | 28.5 (28.3–37.1) | 24.0 (23.9–37.0) | 7/8 | 7,875 | 7,875 |
| 32² labels, all 1 | 30.5 (30.0–39.7) | 26.0 (25.8–39.8) | 7/8 | 7,875 | 7,875 |
| 128² labels, all 0 | 139.5 (137.2–432.6) | 60.5 (58.6–110.8) | 8/8 | 100,035 | 100,035 |
| 128² labels, all 1 | 163.6 (159.6–253.2) | 93.5 (92.9–132.4) | 8/8 | 100,035 | 100,035 |
| ZYX maximum | 3,305.3 (3,232.5–5,104.6) | 3,330.8 (3,263.2–4,445.8) | 2/8 | 3,147,416 | 3,147,416 |
| ZYX Gaussian | 5,149.8 (5,096.1–7,154.5) | 5,559.1 (5,129.0–7,826.9) | 3/8 | 3,246,377 | 3,246,377 |
| ZYX phase correlation | 16,064.6 (15,704.5–31,826.0) | 16,100.6 (15,789.2–22,679.5) | 4/8 | 6,471,932 | 6,471,980 |

Inputs used NumPy seed 763, standard normal Float32 YX (96,128) and
ZYX (64,96,128) arrays in sequence and UInt8 masks. Random foreground
was the positive half of the YX image. Uniform sizes are given in the table.
Maximum and median used width 3, Gaussian used σ = 1, labeling used
four neighbors and phase correlation used a two-pixel shift on Y. YX
maximum, Gaussian and median reused destinations. Other calls allocated
their results. Batch sizes were 20 for YX maximum and uniform labels,
10 for YX Gaussian, Sobel and random labels, 3 for EDT, 2 for median and
1 for each ZYX operation.

## Repeating the installed-wheel checks

Use a fresh Python 3.12.16 environment with the locked qim3d test group
and qim3d installed. Run from the qim3d root. After installing the
candidate, use this environment's Python directly so a dependency sync
cannot remove the wheels. The following commands target macOS ARM64.

```sh
set -e
feed=/Users/jrh630/repositories/ChunkProcessing/target/candidate-e3570b9
unset PYTHONPATH CHUNKPROCESSING_LIB CHUNKPROCESSING_TIFF_LIB
unset CHUNKPROCESSING_ZARR_LIB CHUNKPROCESSING_HDF5_LIB
test "$(cat "$feed/REVISION")" = e3570b9a4da572d00999134f320beba04925045a
(cd "$feed" && shasum -a 256 -c SHA256SUMS)
uv pip install --python "$(command -v python)" --offline --no-index --no-deps \
    "$feed"/chunkprocessing*-0.2.0-py3-none-macosx_11_0_arm64.whl
python -I -c 'import chunkprocessing as cp; assert cp.__version__ == "0.2.0" and cp.API_REVISION == 11; cp.open_backend()'

set -- tests/filters tests/morphology tests/operations \
    tests/processing/test_translation.py tests/processing/test_chunkprocessing_analysis.py \
    tests/processing/test_structure_tensor.py tests/processing/test_local_thickness.py \
    tests/segmentation/test_segmentation.py
export QIM3D_TEST_NATIVE=1 QIM3D_TEST_WHEEL=1 QIM3D_TEST_TIFF=1 QIM3D_TEST_ZARR=1 QIM3D_TEST_HDF5=1
QIM3D_BACKEND=require python -B -m pytest -q "$@"
QIM3D_BACKEND=auto python -B -m pytest -q "$@"
QIM3D_BACKEND=auto python -B -m pytest -q "$@" tests/io
QIM3D_BACKEND=require python -B -m pytest -q "$@" tests/test_chunkprocessing_wheel.py
(
    unset QIM3D_TEST_NATIVE QIM3D_TEST_WHEEL QIM3D_TEST_TIFF QIM3D_TEST_ZARR QIM3D_TEST_HDF5
    QIM3D_BACKEND=original python -B -m pytest -q -rs "$@" tests/io
)
unset QIM3D_BACKEND
python -B -m pytest -q tests --ignore=tests/utils/test_server.py --ignore=tests/utils/test_doi.py
```

Repeat the [direct SciPy import checks](CHUNKPROCESSING_REMAINING.md#reproduce-the-current-guarded-subset)
with the candidate environment in both `auto` and `require`.
