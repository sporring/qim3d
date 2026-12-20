# ChunkProcessing experiment

## Batched maximum · 20 December 2026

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
The current PyDLL binding holds the GIL for the full batch. Releasing it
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
[Benchmark](../scripts/benchmark_maximum_calls.py) ·
[Reproduction](CHUNKPROCESSING.md#local-reproduction-and-status)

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
