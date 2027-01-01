# ChunkProcessing Python packages

## Public installation

Use [ChunkProcessing 0.2.0 from PyPI](https://pypi.org/project/chunkprocessing/0.2.0/).
From the qim3d project root, choose the numerical package alone or include
the independently discovered TIFF, Zarr and HDF5 packages.

```sh
python -m pip install ".[chunkprocessing]"
python -m pip install ".[chunkprocessing-all]"
```

The complete extra uses `chunkprocessing[tiff,zarr,hdf5]==0.2.0`, which
pins each format to the same release. For selected formats, install e.g.
`python -m pip install "chunkprocessing[tiff,zarr]==0.2.0"` alongside qim3d.
The base installation and `qim3d[all]` remain independent of native wheels.

With uv, include the desired extra when syncing or running from the project.
For example, to run an existing script with all four packages, use

```sh
uv run --locked --no-default-groups --extra chunkprocessing-all python my_script.py
```

Leave `PYTHONPATH` and all `CHUNKPROCESSING*_LIB` overrides unset and
restart Python after switching from a source build. The default `auto`
mode discovers the bundled libraries. Set `QIM3D_BACKEND=original` for a
control or `require` for strict numerical checks. The numerical binding
requires API revision 11 or later and validates its native library on open.

### Test the released wheels

The manual Tests workflow runs the following selection after ordinary tests.

```sh
QIM3D_TEST_NATIVE=1 QIM3D_TEST_WHEEL=1 QIM3D_TEST_TIFF=1 QIM3D_TEST_ZARR=1 QIM3D_TEST_HDF5=1 \
    uv run --locked --no-default-groups --group test --extra chunkprocessing-all \
    python -m pytest tests/test_chunkprocessing_wheel.py tests/filters tests/morphology \
    tests/io tests/operations tests/processing/test_translation.py \
    tests/processing/test_chunkprocessing_analysis.py tests/processing/test_structure_tensor.py \
    tests/processing/test_local_thickness.py tests/segmentation/test_segmentation.py
```

### PyPI verification · 1 January 2027

All 16 wheel hashes in `uv.lock` matched the GitHub Actions manifest at
`e3570b9`. On macOS ARM64 with Python 3.12.16 and NumPy 2.5.5, the four
installed packages and their loaded native libraries matched the wheels
downloaded by pip. The numerical library reported API revision 11 and ABI 3.
The workflow selection passed 610 tests locally. The separate required-native
numerical selection passed 448 tests. Neither run had failures or skips.
In a second environment, pip installed only the core for `chunkprocessing`
and added the three formats for `chunkprocessing-all`.
See the [0.2.0 candidate acceptance report](CHUNKPROCESSING_CANDIDATE_0.2.0.md)
for the macOS ARM64 payload hashes, test baseline and performance measurements.

## Development installation

Use these alternatives only to test unreleased changes. Keep the Python
binding and native library from the same build.

### Run from source

Use stable Rust with Cargo and a supported Python environment. Keep
ChunkProcessing beside qim3d or pass `--source /path/to/ChunkProcessing`.
For `--storage`, place [geotiff-rust `39e1615`](https://github.com/sporring/geotiff-rust/tree/39e1615f2f94d68b27ccc6f69615943907a38ee5)
beside ChunkProcessing.

```sh
# Run your script against the developer numerical library.
uv run --locked --no-default-groups python -m scripts.run_chunkprocessing -- my_script.py

# Include native dispatch checks and all three storage libraries.
uv run --locked --no-default-groups --group test python -m scripts.run_chunkprocessing --storage -- -m pytest tests/filters tests/morphology tests/io tests/operations tests/processing/test_translation.py tests/processing/test_chunkprocessing_analysis.py tests/processing/test_structure_tensor.py tests/processing/test_local_thickness.py tests/segmentation/test_segmentation.py
```

The [runner](../scripts/run_chunkprocessing.py) uses the current checkout,
including uncommitted changes. It runs Cargo with `--locked --release`,
keeps incremental artifacts in qim3d's ignored `build/chunkprocessing-target`
or `--target-dir PATH`, and launches a fresh Python process with
`PYTHONPATH`, `CHUNKPROCESSING_LIB` and any requested format paths set.
The child receives the appropriate native test switches. Neither the
parent environment nor the source trees need modifications. Normal
`QIM3D_BACKEND` policies still apply. Use `require` for eligible calls,
`original` for a control and the default `auto` for unchanged scripts.
For manual setup see the [numerical source build](CHUNKPROCESSING.md#local-reproduction-and-status),
[TIFF](CHUNKPROCESSING_TIFF.md#local-build-and-verification) and
[HDF5 and Zarr](CHUNKPROCESSING_STORAGE.md#reproduction) instructions.

### Test locally built developer wheels

In a fresh environment, install qim3d itself and its test dependencies.
The smoke test checks installed distribution metadata. Point `feed` to
the local build directory with one wheel per package for this host.
Leave `PYTHONPATH` and all library overrides unset. For the
full storage suite, install all four wheels. Only the core wheel is
needed for numerical operations.

```sh
feed=/path/to/matching/feed
(cd "$feed" && shasum -a 256 -c SHA256SUMS)
python -m pip install --no-index --no-deps "$feed"/chunkprocessing*-0.2.0.dev1-*.whl
python -c "import chunkprocessing as cp; assert cp.API_REVISION >= 11; cp.open_backend()"
QIM3D_TEST_NATIVE=1 QIM3D_TEST_WHEEL=1 QIM3D_TEST_TIFF=1 QIM3D_TEST_ZARR=1 QIM3D_TEST_HDF5=1 \
    python -m pytest tests --ignore=tests/utils/test_server.py --ignore=tests/utils/test_doi.py
```

### v0.2.0 development verification

#### API revision 11 · 30 December 2026

On macOS ARM64, Python 3.12.16, tested ChunkProcessing
`7942d177ed22b37108e43fc3a94e5846b8cb9742` with ABI 3. The neighboring
checkout contained ongoing benchmark work under `benchmarks/`. The
wrapper and numerical crates matched the commit. The source runner
and a locally packaged wheel both passed `open_backend()`. The loaded
threshold symbol resolved to the following files. The installed library
matched the wheel member.

| Python module | Loaded library | Library SHA-256 |
|---|---|---|
| `../ChunkProcessing/bindings/python/chunkprocessing.py` | `/private/tmp/qim-planar.pm5V8NeK/target/release/libchunkprocessing_ffi.dylib` | `5d22a7e3535b6ffcfbd03c0b8b66fec961e9373cb0bd2d72694cb123bad515b5` |
| `/private/tmp/qim-planar.pm5V8NeK/venv/lib/python3.12/site-packages/chunkprocessing/__init__.py` | `/private/tmp/qim-planar.pm5V8NeK/venv/lib/python3.12/site-packages/chunkprocessing/libchunkprocessing_ffi.dylib` | `afb4a08c509f3b86b1c6c48c965af497c8742ff515b8e252e0a45b6aeddc777d` |

Before adaptation, 48 of the 413 numerical tests failed. The new zero
exterior default affected Gaussian results and fast-path selection.
The simulated incomplete library also needed the current ABI to reach
export validation. All previous cases passed with explicit boundary
selection and the updated compatibility checks. A real revision 4
package and an ABI 2 library override were rejected before writes in
require and fell back correctly in auto.

The numerical suite passed **448 tests each in require and auto**.
New cases cover 23 planar checks, eight private correlation fields
and four stale package selections. The installed numerical wheel passed
467 tests including package checks. The manual workflow selection with
all storage libraries passed 591 tests locally. With direct SciPy imports
blocked in qim3d, 134 checks passed in each mode. Without ChunkProcessing,
124 passed and 324 opt-in cases skipped. All ten upstream planar tests
passed. The source and wheel also agreed on the 540 additional
rank and compound morphology cases. See the [planar contract](CHUNKPROCESSING.md#planar-dispatch)
for differences from public qim3d operations.

##### Warm planar measurements

Run `python -m scripts.run_chunkprocessing -- -m scripts.benchmark_planar`.
One worker on Apple silicon. **StackProcessing and ChunkProcessing were
running concurrently.** Treat these as provisional timings. Each cell
reports the median of three batch medians and their range in microseconds.
Each batch discards two warm-ups and times seven calls. Backend order
alternates. Every output is checked outside the timer.

Inputs are 96 × 128 Float32 unless specified. The filters use size 3 or
Gaussian σ = 1. Sampling interpolates at quarter-pixel offsets. Labeling
and distance use a UInt8 mask with approximately half foreground.
Uniform labeling uses four neighbors and the indicated square size.
Scratch counts only temporary numerical arrays, excluding output,
input, Python metadata, FFT plan tables and process RSS. Maximum, median,
Gaussian and sampling reuse output. Sobel, labels and EDT allocate it.

| qim3d operation | Original µs | Required native µs | Native scratch bytes |
|---|---:|---:|---:|
| Maximum | 191.79 (179.29–205.83) | 27.29 (25.46–29.00) | 0 |
| Median | 1334.58 (1285.38–1372.29) | 932.67 (914.75–934.96) | 36 |
| Gaussian | 109.25 (108.71–109.96) | 65.75 (64.08–92.88) | 49152 |
| Reflected Sobel | 127.62 (126.58–128.29) | 56.54 (55.58–57.17) | 0 |
| EDT | 614.00 (602.96–627.96) | 339.62 (330.67–342.88) | 3072 |
| Linear sampling | 264.96 (248.92–266.54) | 193.29 (189.67–196.67) | 0 |
| Random labels | 108.62 (106.21–290.04) | 166.08 (165.42–174.46) | 24580 |
| 8² labels, all 0 | 16.33 (15.79–16.46) | 14.00 (13.96–14.54) | 132 |
| 32² labels, all 0 | 18.79 (18.67–23.58) | 19.46 (19.29–41.79) | 2052 |
| 128² labels, all 0 | 58.00 (57.71–59.17) | 91.96 (88.83–92.79) | 32772 |
| 8² labels, all 1 | 16.12 (16.08–17.17) | 14.29 (14.00–16.79) | 132 |
| 32² labels, all 1 | 20.71 (20.21–20.83) | 19.62 (19.38–20.25) | 2052 |
| 128² labels, all 1 | 90.58 (90.46–90.75) | 105.29 (105.08–130.62) | 32772 |

The following calls use the selected binding directly and reuse all
destinations. Tensor smoothing and integration each use σ = 1 and
radius 3. Editing clears components of at most four pixels. Signed
distance uses a four-pixel band. FFT timings exclude planning and use
one reusable buffer sized to the larger requirement.

| Binding operation | Warm µs | Required scratch bytes |
|---|---:|---:|
| Gradient XY | 19.58 (18.96–20.83) | 0 |
| Hessian XX, XY, YY | 29.38 (29.21–32.12) | 0 |
| Normalized Sobel | 21.79 (21.71–22.25) | 0 |
| Tensor fields | 220.00 (219.50–220.46) | 16384 |
| Edit | 166.25 (165.58–170.17) | 122892 |
| Signed distance | 599.08 (589.21–601.46) | 101376 |
| Real FFT | 37.38 (37.25–38.33) | 13568 |
| Preserving inverse | 38.67 (38.46–39.12) | 62976 |

#### API revision 4 · 29 December 2026

Tested the working tree at `acce3b061398794c94ebfb2a9b0111f4fe607f12`
with uncommitted changes, ABI 2 and Python 3.12.16 on macOS ARM64.
Both the source runner and the locally built numerical wheel used
release builds. The loaded threshold symbol resolved to the following
libraries. The installed binary matched the wheel member byte for byte.

| Python module | Loaded library | Library SHA-256 |
|---|---|---|
| `../ChunkProcessing/bindings/python/chunkprocessing.py` | `/private/tmp/qim-tensor.FY4AAdQk/target/release/libchunkprocessing_ffi.dylib` | `2b955a7595dacaf65a35a5b84edcd345833b15dc45e1b09cd93f3e61549da0cc` |
| Installed `chunkprocessing/__init__.py` | `/private/tmp/qim-tensor.FY4AAdQk/venv/lib/python3.12/site-packages/chunkprocessing/libchunkprocessing_ffi.dylib` | `692c4a3f77623bd7314a627820edc9ba66309246659250aec85a29e52e7b4387` |

The numerical selection passed 413 tests each in require and auto,
up from 402. The 11 additional cases cover stale revisions, integer
convolution ties, tensor destinations and fiber direction. With direct
SciPy imports blocked in qim3d, 134 checks passed in each mode.
The installed wheel passed 272 checks including both tensor modules and incompatible
library tests. A real revision 2 package and a stale ABI 1 override both
failed before writes in require and fell back correctly in auto.

Compared with qim3d `f0ab585` and the revision 2 wheel, all 48 tensor
arrays matched byte for byte across four shapes, Float32, Float64 and
seeded UInt16 inputs, both output forms and signed directions. Native
field addresses matched the returned arrays. The other 78 baseline
results also matched. Source and wheel agreed with independent vote
calculations on 540 median and morphology cases. The same 36 reflected
cases with oversized footprints on a 2 × 3 × 7 image differed from SciPy
as in revision 2.

Two single-threaded runs on a 64 × 96 × 128 volume gave the following
median ranges in milliseconds after two warm-ups and seven timed calls
per run. Float32 tensors used sampled derivatives at σ = 1 and ρ = 2.
The UInt16 median reused its destination. Traced peaks exclude returned
array data and do not measure process RSS.

| Operation | Revision 2 | Revision 4 | Revision 4 peak traced overhead |
|---|---:|---:|---:|
| Smallest direction | 287.6–297.1 | 285.3–295.1 | 249 kB |
| Full basis | 309.3–315.9 | 309.1–313.3 | 250 kB |
| Seven-vote median | 33.1–33.4 | 31.8–32.8 | 3.2 kB |

#### API revision 2 · 28 December 2026

Tested the clean ChunkProcessing checkout at `2a69c82` and the four local
`0.2.0.dev1` wheels on macOS arm64 with Python 3.12.16. The feed's
`REVISION` file says `local-working-tree`, so the wheel provenance is
local. All checksums passed. Each installed native library matched the
corresponding wheel member. The numerical wheel SHA-256 was
`5a5f993e5b470399c5a13bd48882779e7f3e9546d60d26a547335c7e2b0556e6`.

| Overlapping selections | Revision 1 passes | Revision 2 passes |
|---|---:|---:|
| Consumer prompt, require / auto | 399 / 399 | 402 / 402 |
| Earlier source selections, require / auto | 332 / 438 | 335 / 441 |
| Manual workflow with TIFF, Zarr and HDF5, run locally | 542 | 545 |
| Installed wheel, development, native and buffer tests | 238 | 243 |
| Direct SciPy imports blocked, require / auto | 134 / 134 | 134 / 134 |

These selections ran without skips. The three added source cases cover
revision 1 with packed masks and acceptance of revisions 2 and 3. The
wheel tests distinguish two more native revision failure modes. Without
ChunkProcessing, 63 tests passed and 75 opt-in checks skipped.

With qim3d installed and all four local wheels enabled, the offline
suite passed 759 tests with 84 warnings and no skips. It excluded the
server and DOI modules. The installed-package smoke test also passed
outside the source import path. Windows and Linux remain unverified.

The loader resolved the threshold symbol to the following binaries.

| Selection | Python module and loaded library | Library SHA-256 |
|---|---|---|
| Source | `../ChunkProcessing/bindings/python/chunkprocessing.py`, `/private/tmp/qim-api2.YfgEPWyh/target/release/libchunkprocessing_ffi.dylib` | `dca93654cb67bc2b11a9d835ab08d1b0d377cf1af6a3cfdfe0581ce9eb6bb4ef` |
| Wheel | `chunkprocessing/__init__.py`, `/private/tmp/qim-api2.YfgEPWyh/venv/lib/python3.12/site-packages/chunkprocessing/libchunkprocessing_ffi.dylib` | `006c7189627afc27d788e10afd3a140e76e1416bfca44303449d9b0be6cb05a6` |

Both builds matched all 78 results from the earlier revision 1 wheel
using qim3d `f85577c` for the reference run. The two revision 2 libraries
also agreed with independent coordinate and vote calculations on 540
median and compound morphology cases. Integer Gaussian smoothing retained
ZYX order and truncation after each pass across all five boundary modes.
Repeated seven-vote median calls reused one loaded library and required
14 bytes of pixel scratch. With a caller-owned 64 × 96 × 128 UInt16
destination, peak traced allocations were 3,273 bytes or less.

An actual revision 1 wheel with packed masks and a stale `f4dc423` native
override both failed before writes in required mode. Automatic mode
returned the reference result. Tests also simulate a future cumulative
revision, an incorrect ABI, a low native revision, a missing revision
query and an incomplete export set. Required mode preserves the loader's
failure reason. Failed computations are never retried.

#### Earlier revision 1 snapshot

On 27 December 2026 the manual workflow pin and the clean checkout both
identified `01a8ad794b47de9c5374077342ff4f85b5a2065f`. The Python binding
sources and C header were unchanged from `6702db2`. The Rust bridge now
adapts the [new argument order](CHUNKPROCESSING.md#whole-array-python-migration).
Two new tests lend equally sized output and scratch arrays for median
and Euclidean distance so length checks alone cannot hide a swap.

| Selection on macOS arm64, Python 3.12.16 | Passed |
|---|---:|
| Required source backend including buffers and translation | 332 |
| Automatic source backend including translation | 438 |
| Manual workflow selection run locally with TIFF, Zarr and HDF5 | 542 |
| Installed numerical wheel, package, development, filter and buffer tests | 238 |

These selections overlap. All four passed without skips. The
[guarded subset](CHUNKPROCESSING_REMAINING.md#reproduce-the-current-guarded-subset)
passed 134 tests in each mode with direct SciPy imports blocked.
The offline source run passed 741 tests with 84 warnings. It excluded
the server and DOI modules and skipped 13 wheel-only tests that passed
in the installed environment. A separate run without ChunkProcessing
passed 60 tests and skipped 75 native checks.

We compared this build with the previous working-tree build in required
mode. All 78 comparisons agreed across shapes 2×3×7, 3×5×63, 4×7×64,
9×17×65, 11×19×129 and 32×64×64. Complete arrays matched byte for byte for threshold,
minimum, maximum, median, Gaussian smoothing and derivatives, Sobel,
distance, labeling, spline zoom and phase correlation. Component counts
and bounding boxes matched exactly.

The runner imported `bindings.python.chunkprocessing` from
`../ChunkProcessing/bindings/python/chunkprocessing.py`. The loaded
source library was `/private/tmp/qim-cp-next.mENTgUQh/target/release/libchunkprocessing_ffi.dylib`
(SHA-256 `83faf40abfb1c00685e6b6344ea12ab65c619afb0b817bdf6aa3e3d725f4da0c`).
The separately built wheel had SHA-256
`7c50a5492333762b00650fad4c8ebbb5f7029547c25421d0830fe8cb8a8bebc1`.
In a fresh environment with no overrides, Python imported
`chunkprocessing/__init__.py` and loaded the adjacent `libchunkprocessing_ffi.dylib`
from site-packages. Its bytes matched the wheel member exactly.

### Whole-array migration verification on 27 December 2026

This earlier trial tested qim3d based on `2d62cee` on macOS arm64,
Python 3.12.16. At build start the ChunkProcessing checkout at `6702db2`
had 83 tracked changes and two untracked files, including Rust changes
to the complete-volume entry points. The Python binding files were
identical to those in the commit.

| Selection | Passed |
|---|---:|
| Required source backend including buffers and translation | 330 |
| Automatic source backend including translation | 436 |
| Manual workflow selection with all storage adapters, run locally | 540 |
| Clean `6702db2` archive, numerical migration, filters, buffers, translation, analysis and spatial tests | 301 |
| Installed numerical wheel, package, development, filter and buffer tests | 236 |

These selections overlap. All five ran without skips. A separate run
without ChunkProcessing passed 60 tests and skipped 73 opt-in checks.
The broader offline source run passed 739 tests and skipped the 13
wheel-only checks, which passed in the installed environment. It excluded
the server and DOI modules and reported 84 warnings.
The [source commands](CHUNKPROCESSING.md#local-reproduction-and-status)
exercise the first two selections.

The source process imported `bindings.python.chunkprocessing` from
`../ChunkProcessing/bindings/python/chunkprocessing.py`. The selected
library was `/private/tmp/qim-migration.lXqS4Fww/target/release/libchunkprocessing_ffi.dylib`
(SHA-256 `6c92d51866d2f9670b41504dcec6a7d189fc67b68387841316545e79319a4c3f`).
The SHA-256 of `git diff 6702db2 -- crates/chunkprocessing/src crates/chunkprocessing-ffi/src bindings/python`
in ChunkProcessing was `e96a59912b59f9df61b2564f63e6146b3adbc639206c9a5747de20d97b772bfe`.
The separate local wheel had SHA-256
`dc94fec02e4581d060c8449083fedced272d12948ec0a63457d9afca1c30ed87`.
Its isolated environment loaded `chunkprocessing/__init__.py` and the
adjacent library from site-packages with no overrides. The loaded
library matched its wheel member byte for byte.

Two baseline tests patched the removed private loader. They now exercise
public selection and an incomplete export set. No computational call used
the four removed typed convenience methods. The Gaussian path now selects
`gaussian_zyx_into` explicitly. On 11 × 17 × 67 inputs, threshold, minimum,
maximum, median and Gaussian each made one native call and matched all
Boolean or UInt16 samples. Float32 correlation made one call and differed
from the Float64 reference by at most 7.35 × 10⁻⁸. Pointer and allocation
checks passed. The new directional erosion anchor and repeated packed
mask use do not change qim3d's public morphology.

### Packed binary source verification

The `ffe7c84` source build using the runner above passed 534 tests,
including all storage adapters, watershed and local thickness. With the
two consumer suites added, the automatic numerical selection passed 408
tests. The required selection with the two consumer suites and development
binding tests passed 279. These selections overlap and include deliberate
fallback checks. Without ChunkProcessing, 11 focused tests passed and 15
native-only checks skipped.

The broader offline source run passed 733 tests with 13 installed-wheel
checks skipped. It excluded the server and DOI test modules as above.

On macOS arm64, 750 randomized UInt16 checks matched `np.unique` and
four complete 2D and 3D local thickness results matched the original
backend exactly. See the [validation measurements](CHUNKPROCESSING_RESULTS.md#packed-binary-validation).
The following installed-wheel results refer to the earlier revision.

### Developer verification on 26 December 2026

Tested qim3d based on `9c7e45b` with ChunkProcessing `9ed4677` on macOS
arm64, Python 3.12.16. The selections overlap.

| Selection | Passed |
|---|---:|
| Source, required numerical backend | 253 |
| Source, automatic numerical dispatch | 397 |
| Source, direct SciPy imports blocked in the [guarded subset](CHUNKPROCESSING_REMAINING.md#reproduce-the-current-guarded-subset) | 134 in each of auto and require |
| Source, manual workflow selection including storage | 517 |
| Installed wheels, package and development checks | 22 |
| Installed wheels, full offline suite excluding the two network modules above | 737 |

The 253-test selection includes tests that explicitly switch to the
original implementation or trigger fallback. Applying the import guard
to that entire selection blocked 21 such tests. Use the guarded subset
for direct SciPy import checks.

Built all four wheels locally and compared the loaded libraries byte for
byte with their wheel members in a clean environment. Tested the released
0.1.0 Python module and an old native override separately. Both fall back
in `auto` and report an unavailable binding in `require`.

On an 11 × 17 × 67 input with a reused destination, the adapter benchmark
observed one native computation each for threshold, extrema, median,
Gaussian and correlation. Boolean and UInt16 results matched exactly.
Float32 correlation differed from the Float64 reference by at most
7.35 × 10⁻⁸. Packed threshold tests verified the original pointers, zero
padding and exact counts across word boundaries. Intel and AMD validation
is pending.

## Pre-release verification history

The [current contract](CHUNKPROCESSING.md#chunkprocessing-020-contract)
supersedes the older adapter descriptions below. The remaining sections
record the 0.1.0 trials and their original commands for reproducibility.

See [consumer acceptance for Actions run 51168803403](CHUNKPROCESSING_ACCEPTANCE.md)
for the exact 0.1.0 wheel hashes, core-only installation, comparison with
the local baseline and the separate storage checks.

## Local candidate provenance

The tested qim3d code matches `4a23398` on `chunkProcessingBackend`.
The Python API revision 1 source pin is ChunkProcessing
`497b1557942099c2447e2f4b7a16ffa1e4936ce3`. Two local 0.1.0 builds have
the same filename. Use the SHA-256 below for the refreshed `0.1.0-api1`
wheel. The earlier trial at `a26188c` is recorded separately.

The refreshed feed was built before the commit. Its `REVISION` still says
`local-working-tree`. All 308 files in its source archive matched the
corresponding Git blobs at the pin. The wheel's `__init__.py` and
`_native.py` matched the committed Python bindings byte for byte. All feed
checksums passed. These checks establish source agreement. The local
binary has separate provenance from a GitHub Actions build.

Current qim3d [discovers optional storage wheels independently](CHUNKPROCESSING_STORAGE.md#independent-storage-discovery).
The [fixture snapshot](../tests/fixtures/chunkprocessing/README.md) records
provenance and comparison commands for the four shared test files.

## Historical 0.1.0 contract

- Leave the default `QIM3D_BACKEND=auto` and all public signatures unchanged.
  `original` must bypass discovery. `auto` can fall back before execution.
  `require` reports unavailable builds with RuntimeError and unsupported
  operations with NotImplementedError. Propagate failures after dispatch.
- For `API_REVISION == 1`, call `chunkprocessing.open_backend(path)`
  lazily with the current `CHUNKPROCESSING_LIB` or `None`. Use the returned
  object's public methods and plans throughout each operation. The package
  owns library resolution, validation and successful selection caching.
  Never reuse a previous override after it changes or retry an invalid
  override with the bundle. Catch `BackendUnavailableError` only at open.
  Verify recovery after failed selection and propagate all execution errors.
- Use the static revision 1 operation contracts. Reject unknown revisions
  before touching outputs. Retain the explicit-handle compatibility path
  for the unversioned API in early 0.1 wheels and source builds. Prefer
  an explicitly configured source adapter for development overrides.
- Call `backend.validate_sampling_source(src)` before reading sampling
  inputs, including before floating bounds checks. Require identity on
  success. Reject unsafe storage before execution without repacking.
  Keep ABI inspection for pointer and call-count checks in test tooling.
- Keep existing dtype, layout, allocation, workspace and numerical
  decisions in the adapter. Require actual native calls with the original
  pointers, unchanged input, destination identity and no additional
  image-sized allocations. Verify missing, incomplete and wrong ABI builds
  before output writes. Exercise automatic top-hat dispatch without a path.
- Pin the four shared test vectors under `tests/fixtures/chunkprocessing`
  with upstream provenance. Resolve them from the tests independently of
  package layout. Preserve every numerical assertion and tolerance.

## Local wheel

Use a fresh Python 3.12 environment with qim3d's test dependencies. From
the qim3d root, in a POSIX shell, the following uses the local feed only
for ChunkProcessing. The first dependency sync needs the usual qim3d
dependencies available in the cache or on their configured indexes.

```sh
set -eu
unset PYTHONPATH CHUNKPROCESSING_LIB QIM3D_BACKEND
unset CHUNKPROCESSING_TIFF_LIB CHUNKPROCESSING_ZARR_LIB CHUNKPROCESSING_HDF5_LIB
trial=$(mktemp -d)
export UV_PROJECT_ENVIRONMENT="$trial/venv"
uv sync --frozen --no-default-groups --group test --python 3.12
. "$trial/venv/bin/activate"
feed=../ChunkProcessing/build/packages/0.1.0-api1
wheel="$feed/chunkprocessing-0.1.0-py3-none-macosx_11_0_arm64.whl"
expected=a2c2d2a36caf6ae6aaeab6dbf4a6721b90b234a740f62c40dd3b3c369252a248
```

The wheel can be copied anywhere. Set `wheel` to that file instead if no
checkout is present. For another build use its own reviewed SHA-256, even
if the version is unchanged. For an Actions artifact replace the final
three assignments with the next section. Then use the common verification
steps. Use a fresh environment for each candidate.

## Pinned GitHub Actions artifacts

Use an authenticated GitHub CLI with read access. Select the successful
`Candidate packages` workflow run at the pinned revision. Use the final
artifact produced by the `verified` job. The workflow targets macOS arm64
and x86-64, Linux x86-64 and Windows x86-64. Set `RUN_ID`, `WHEEL_NAME`
and the independently reviewed `WHEEL_SHA256` for the target wheel. The
local wheel digest above is specific to the local build.

[Run metadata](https://cli.github.com/manual/gh_run_view) includes the
head revision, status and conclusion. [Download by run ID and artifact
name](https://cli.github.com/manual/gh_run_download) into a fresh directory.

```sh
repo=sporring/ChunkProcessing
revision=a2dbb1c6d888d6dc5ef4b95ac967d90e5d98e9f7
RUN_ID=51168803403
artifact="chunkprocessing-$revision"
: "${RUN_ID:?}" "${WHEEL_NAME:?}" "${WHEEL_SHA256:?}"
observed=$(gh run view "$RUN_ID" -R "$repo" \
    --json headSha,status,conclusion,workflowName \
    --jq '[.headSha,.status,.conclusion,.workflowName] | join(" ")')
test "$observed" = "$revision completed success Candidate packages" || exit 1
gh run download "$RUN_ID" -R "$repo" --name "$artifact" --dir "$trial/artifact"
wheel=$(python -I - "$trial/artifact" "$revision" "$WHEEL_NAME" <<'PY'
from hashlib import file_digest
from pathlib import Path
import sys
feed = Path(sys.argv[1])
if (feed / "REVISION").read_text().strip() != sys.argv[2]:
    raise SystemExit("Feed revision mismatch")
manifest = []
for path in sorted(feed.iterdir()):
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"Unexpected feed entry {path}")
    if path.name != "SHA256SUMS":
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        manifest.append(f"{digest}  {path.name}\n")
if "".join(manifest).encode("ascii") != (feed / "SHA256SUMS").read_bytes():
    raise SystemExit("Feed checksum mismatch")
matches = [p for p in feed.glob("chunkprocessing-*.whl") if p.name == sys.argv[3]]
if len(matches) != 1:
    raise SystemExit("Expected one numerical wheel")
print(matches[0])
PY
)
expected=$WHEEL_SHA256
```

Record the repository, workflow, full commit, run ID and attempt, artifact,
wheel name, digest, OS, CPU and interpreter with the results. Keep matching
source and license notices with distributed binaries. The consumer trial
used the supplied download of artifact `17599515592`. To repeat with
that ZIP, extract into a fresh `$trial/artifact` directory and run the
revision, manifest and wheel checks above, skipping the GitHub CLI calls.

## Install and verify either candidate

```sh
python -I - "$wheel" "$expected" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
if sha256(Path(sys.argv[1]).read_bytes()).hexdigest() != sys.argv[2].lower():
    raise SystemExit("Wheel checksum mismatch")
PY
uv pip install --python "$UV_PROJECT_ENVIRONMENT" --no-index --no-deps "$wheel"
python -I -B - "$wheel" <<'PY'
from importlib.metadata import distribution
from pathlib import Path
import sys, zipfile
import chunkprocessing as cp
dist = distribution("chunkprocessing")
assert cp.__version__ == dist.version
assert cp.API_REVISION == 1
assert cp.open_backend() is cp.open_backend()
assert Path(cp.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
with zipfile.ZipFile(sys.argv[1]) as archive:
    for name in archive.namelist():
        if name.startswith("chunkprocessing/") and not name.endswith("/"):
            assert dist.locate_file(name).read_bytes() == archive.read(name), name
print(cp.__version__, cp.__file__)
PY
export QIM3D_TEST_NATIVE=1
QIM3D_TEST_WHEEL=1 python -B -m pytest -q tests/test_chunkprocessing_wheel.py \
    tests/filters/test_chunkprocessing_buffers.py tests/processing/test_translation.py
QIM3D_BACKEND=require python -B -m pytest -q tests/filters/test_chunkprocessing_native.py \
    tests/filters/test_filters.py tests/morphology tests/operations/test_operations.py \
    tests/operations/test_chunkprocessing_spatial.py tests/processing/test_structure_tensor.py \
    tests/processing/test_chunkprocessing_analysis.py
QIM3D_BACKEND=auto python -B -m pytest -q tests/filters tests/morphology tests/operations \
    tests/segmentation/test_segmentation.py tests/generate tests/processing/test_structure_tensor.py \
    tests/processing/test_chunkprocessing_analysis.py
```

Use the environment's Python directly. Another project sync may remove
the separately installed candidate. For Windows use the environment's
`Scripts/python.exe` and the same environment variables and test arguments.
Repeat on each published platform and supported interpreter. No compiler
is required for these checks.

For the broader offline core run keep the three storage switches unset.
The server and DOI tests are excluded to match the local baseline.

```sh
QIM3D_BACKEND=auto QIM3D_TEST_NATIVE=1 QIM3D_TEST_WHEEL=1 \
    python -B -m pytest -q tests --ignore=tests/utils/test_server.py \
    --ignore=tests/utils/test_doi.py
```

### Separate four-wheel check on macOS arm64

Use another fresh test environment. Set `feed` to the verified extracted
artifact directory. Check all four wheel digests against the
[acceptance report](CHUNKPROCESSING_ACCEPTANCE.md). Keep all library
variables unset. The private handles below are used only to confirm
which files the installed packages loaded.

```sh
uv pip install --python "$UV_PROJECT_ENVIRONMENT" --no-index --no-deps \
    "$feed"/chunkprocessing*-0.1.0-py3-none-macosx_11_0_arm64.whl
python -I -B - "$feed" <<'PY'
from importlib import import_module
from pathlib import Path
import os, sys, zipfile

for suffix in ("", "_tiff", "_zarr", "_hdf5"):
    name = "chunkprocessing" + suffix
    assert name.upper() + "_LIB" not in os.environ
    package = import_module(name)
    assert package.__version__ == "0.1.0"
    if not suffix:
        assert package.API_REVISION == 1
    lib = package._library() if suffix else package.open_backend()._lib
    loaded = Path(lib._name).resolve()
    assert loaded.is_relative_to(Path(sys.prefix).resolve())
    assert loaded.parent == Path(package.__file__).resolve().parent
    wheel = Path(sys.argv[1]) / f"{name}-0.1.0-py3-none-macosx_11_0_arm64.whl"
    with zipfile.ZipFile(wheel) as archive:
        assert loaded.read_bytes() == archive.read(f"{name}/{loaded.name}")
    print(name, loaded)
PY
```

To reproduce the consumer I/O check, run the following in a fresh
process with all four library overrides unset. The test switches enable
native instrumentation. Installing a format wheel is sufficient for
normal dispatch. Repeat in a core-only environment without the three
format switches to verify that optional I/O stays on the host.

```sh
QIM3D_TEST_NATIVE=1 QIM3D_TEST_TIFF=1 QIM3D_TEST_ZARR=1 QIM3D_TEST_HDF5=1 \
    python -B -m pytest -q tests/io/test_chunkprocessing*.py \
    tests/processing/test_translation.py
```

## Local API revision 1 verification

Installed the checksum-verified wheel offline into an isolated Python
3.12.16 environment with NumPy 2.5.5 on Apple M1, macOS arm64. Verified
the installed package files against the archive. Tests ran from a separate
qim3d snapshot without a bridge, checkout path, numerical override or Rust
compiler. The explicit source test used the two binding files extracted
from `497b155` on `PYTHONPATH` and selected the local wheel's library by path.

| Selection | Result |
|---|---:|
| Required native, original selection | 253 passed |
| Required native with the 13 wheel tests | 266 passed |
| Automatic dispatch | 388 passed |
| Wheel, buffer and translation tests | 58 passed |
| Four installed wheels, storage and translation with explicit format paths | 89 passed |
| Early wheel, required suite plus buffers, translation and wheel tests | 306 passed, 5 revision-specific skips |
| Source, same selection without an installed wheel | 298 passed, 13 wheel skips |
| No wheel or override, automatic selection | 130 passed, 258 opt-in skips |

Selections overlap. Tests cover a cached default, a relocated library,
relative path changes, invalid overrides, incompatible exports and recovery
after an unavailable selection. Execution exceptions propagate even when
their type is `BackendUnavailableError`. Sampling preflight preserves dense
and strided sources by identity. Pointer, allocation and single-call checks
remain in the native suites. Instrumentation uses the selected backend's
actual handle, independent of the module's cached default.

### Speed relative to original qim3d

One worker, 64 × 96 × 128 read-only UInt16 input, allocating outputs,
control at `6bebbc4`, two warm-up rounds then ten alternating rounds.
The threshold benchmark averages 50 calls per round. Each route's full
output matched its control exactly on this input.

| Operation | Original ms | Public backend warm-ups ms | Public backend median ms | Speedup |
|---|---:|---:|---:|---:|
| Threshold | 0.02625 | 0.0371, 0.0352 | 0.03352 | 0.78× |
| Maximum 3³ | 19.062 | 0.500, 0.444 | 0.473 | 40.27× |
| Minimum 3³ | 18.806 | 0.505, 0.443 | 0.449 | 41.87× |
| Median 3³ | 269.834 | 18.068, 18.011 | 17.819 | 15.14× |
| Gaussian σ = 1 | 10.676 | 3.878, 3.855 | 3.862 | 2.76× |

A separate maximum run with reused output measured one native call,
zero error, 0.481 ms median and 1,430 peak traced bytes for a 1,572,864-byte
output. Initial selection took 13.62 ms. The six-shape maximum no-op
control measured 9.19 µs through qim3d, 3.36 µs through the private
explicit-handle adapter and 0.61 µs through ctypes alone. These are medians
of the six warmed medians. They include validation at each layer.
The earlier no-op measurement was taken on a separate run. Host load
prevents attributing the difference to the new API alone.

Float32 translation at the same shape took 13.264 ms with NumPy and
11.223 ms with the wheel (1.18×). Traced peaks were 21.33 and 6.17 MiB.
Python tracing excludes some native allocations. Use the reproduction
commands below for both trials.

## Earlier verification at `a26188c`

The original 0.1.0 wheel had SHA-256
`b9565bed002a6d8bbe17b32f6b02408c7c52e0dd47f2886128ef75a2d04f6298`.
This section records the pre-revision measurements at qim3d `5bb1a48`
plus the initial wheel integration.

The installed tests used an isolated copy of the existing qim3d dependency
environment and a clean copy of the current qim3d files outside both
checkouts. The local wheel was installed offline. NumPy was 2.5.5, Python
3.12.16 and the host Apple M1, macOS arm64. The installed initializer,
adapter and binary matched the wheel bytes. The local feed checksums and
upstream isolated installation and maximum smoke tests passed. The numerical
runs had no import bridge, `PYTHONPATH`, library override or Rust on PATH.

| Selection | Result |
|---|---:|
| Installed, required native | 253 passed |
| Installed, automatic dispatch | 388 passed |
| Wheel checks, buffer extensions and translation | 53 passed |
| Offline suite, installed numerical wheel only | 654 passed, 64 storage checks skipped |
| Storage and translation with separate source storage adapters and release libraries | 89 passed |
| Source adapter with explicit library, no wheel installation | 253 passed |
| Automatic selection without the package or override | 130 passed, 258 opt-in tests skipped |

Selections overlap. The offline run excluded the server and DOI network
tests and reported 83 warnings. The storage run exposed only the three storage modules
on a separate path. No storage asset came from the numerical wheel.
A separate failure probe used an absent package, a copy missing its native
asset, a loadable ABI 99 library and an incomplete ABI 1 library. Each left
the supplied destination unchanged in required mode and fell back correctly
in automatic mode. A valid relocated override received the native call.
Removing it restored the bundled library. The two deliberately wrong binaries used a local C
compiler. The checked-in wheel tests simulate those exports without one.

### Earlier timing and memory

On the same M1 host, the existing paired benchmark compares the installed
candidate with the unmodified qim3d filters at `6bebbc4`. Input is a
read-only 64 × 96 × 128 UInt16 volume. Times are medians after two warm-ups
and ten alternating rounds, with 50 calls per threshold round and one per
other round. Each native route hit the expected ABI symbol once per call.
The benchmark checks the whole result. Gaussian retains the established
three-count tolerance. All five outputs matched exactly on this input.

| Operation | Original ms | Installed ms | Speedup over original |
|---|---:|---:|---:|
| Threshold | 0.02585 | 0.03266 | 0.79× |
| Maximum 3³ | 20.010 | 0.503 | 39.75× |
| Minimum 3³ | 19.987 | 0.499 | 40.08× |
| Median 3³ | 294.644 | 19.040 | 15.48× |
| Gaussian σ = 1 | 11.818 | 4.142 | 2.85× |

Translation on 64 × 96 × 128 Float32 took 15.45 ms with NumPy and
12.34 ms with the wheel (1.25×). The traced peaks were 21.33 and 6.17 MiB.
The benchmark confirmed two forward transforms and one consuming inverse.

To separate packaging from the kernels, another comparison used the
**same native binary** in two processes. The previous qim3d adapter at
`5bb1a48` used the `a26188c` Python sources and an explicit path to the
wheel binary. The other process used the installed wheel alone. Each
alternated calls to `scripts.benchmark_chunkprocessing.measure` for ten
paired rounds, dropping two and taking the median of the remaining eight
per-process measurements. Each measurement excludes setup and measures
allocations separately. Reuse the destination except for threshold.

| Operation | Source ms | Installed ms | Peak traced bytes, source / installed |
|---|---:|---:|---:|
| Threshold | 0.03483 | 0.03500 | 787287 / 787287 |
| Maximum | 0.47671 | 0.48129 | 1342 / 1318 |
| Gaussian | 4.42783 | 4.30233 | 50786 / 50690 |
| Median | 18.42865 | 18.41340 | 1954 / 1954 |

The allocated maximum output probe peaked at 1,574,326 traced bytes on
both paths for 1,572,864 image bytes. Initial discovery in one fresh
process per route took 14.3 ms from source and 18.8 ms installed.
The six-shape maximum no-op control gave median qim3d dispatch times of
11.74 µs from source and 8.32 µs installed. These separate runs varied
with host load. They show no consistent warm overhead from wheel discovery.
Pointer checks, strict dtype checks, allocation budgets and one call per
filter showed no additional casts or image copies. Python tracing does
not measure every native allocator. No claim is made for other platforms.

Reproduce the installed measurements from a qim3d clone containing the
historical control revision. Only the no-op benchmark needs a C compiler.
None needs Rust or a ChunkProcessing checkout.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
git show 6bebbc4:qim3d/filters/_common_filter_methods.py > "$trial/original.py"
python -B -m scripts.benchmark_maximum_calls --filters "$trial/original.py"
python -B -m scripts.benchmark_maximum_calls "$trial/original.py"
python -B -m scripts.benchmark_translation
python -B -m scripts.benchmark_chunkprocessing '["maximum","require",true,[64,96,128]]'
```
