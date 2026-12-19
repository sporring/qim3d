# ChunkProcessing experiment · 19 December 2026

**Keep the original default.** The opt-in UInt16 maximum is a viable
candidate for upstream integration. It was 5.05–22.13× faster with a new
destination on the five main shapes. Standalone threshold should stay on
NumPy. Both native paths avoided additional pixel buffers, with similar
peak resident memory to the originals. No streaming memory reduction has
been demonstrated in qim3d.

[Specification, pins and commands](CHUNKPROCESSING.md) ·
[Measurements including individual calls](chunkprocessing-results.csv) ·
[Requested binding work](CHUNKPROCESSING_REQUIREMENTS.md)

## Compatibility

| Check | Result |
|---|---|
| Unchanged filters before implementation | 8 passed |
| New tests before implementation | 2 failed and 31 fixture errors from missing selection and dispatch, 8 existing passed |
| Filters without the external adapter on the import path | 29 passed, 14 opt-in tests skipped |
| Filters with auto selection and opt-in checks | 43 passed |
| Opt-in file with require selection | 14 passed, including explicit mode overrides for auto fallback and failure injection |
| Existing morphology and operations/test_operations.py | 10 passed each under original and auto |
| ChunkProcessing reference/qim3d against the local sources | 9 filter checks plus the threshold script passed under each of original and auto |
| External binding and core | 5 Python adapter tests and 30 Rust workspace checks including the allocation test and doctest passed |

A separate deterministic sweep (seed 42) checked 150 random shapes with
axis lengths 1–20 in require mode. Both filters matched and left inputs
unchanged. A metadata regression test initially failed against the adapter
and passed after excluding custom dtype metadata. Measurements below
preceded this final eligibility check. All timed dtypes were untagged.

Scopes overlap. The original filter examples mostly use 2D floating data
and exercise fallback under auto. Native tests spy on ABI calls, verify
byte and plane addresses, check both shared fixtures and compare with
independent NumPy/SciPy calls. Simulated status 3 after writing plane zero
propagated without retry. Tests also cover output guards and identity,
aliases on fallback, Dask seam behavior and repeated pipeline saves.

Used a temporary filter environment with pytest 9.1.1 and this checkout
first on the Python path. Filter tests used `--confcutdir=tests/filters`
and adjacent tests used `--noconftest` because the repository-wide fixture
imports the unrelated I/O stack (nibabel absent). No full qim3d suite,
notebooks, installed-wheel matrix, parallel application or beyond-RAM run.

## Protocol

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
filter stack (median 1,287 ms). Loading the optional adapter and library
separately added a median 4.24 ms, range 3.38–5.69 ms. First calls below
exclude both costs. This matters for one-off small volumes.

Seed 20261219 per shape, full-range C-order UInt16 with the first three
samples set to 0, 32767 and 65535. Compare strict >32767 and centered
reflected size 3. Inputs are read-only. Exclude generation, object
construction, destination pre-touch for reuse, and validation. Time ten
calls, releasing each new output between calls. Warm is the sum of calls
two and three. Steady is the median of the final seven. No trimming.
Throughput counts final voxels once. Speedup divides original by native
median. Each case must pass a separate full-output comparison before
emitting a row. Check reuse identity in the timed loop and count ABI
entries on an untimed verification call. The native qim3d rows require
Rust. Integer and Boolean comparisons were exact across all cases.

### Maximum with a new result

Paired values give original qim3d / strict native qim3d. Peak is process
high-water RSS in MiB through the timed calls. All times are milliseconds.

| Z×Y×X | First | Warm | Steady | Speedup | Mvox/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| 32×64×64 | 4.13 / 1.15 | 7.69 / 1.43 | 3.533 / 0.699 | 5.05× | 37 / 187 | 87.0 / 87.2 |
| 64×96×128 | 21.57 / 2.60 | 38.77 / 4.87 | 18.86 / 2.20 | 8.58× | 42 / 358 | 89.3 / 89.8 |
| 31×65×97 | 5.03 / 0.80 | 9.41 / 1.50 | 4.222 / 0.741 | 5.70× | 46 / 264 | 87.1 / 87.4 |
| 128×256×256 | 230.4 / 14.5 | 483.3 / 35.1 | 227.1 / 12.87 | 17.65× | 37 / 652 | 118.5 / 118.8 |
| 256×512×512 | 2005 / 99.2 | 3981 / 183.3 | 2010.5 / 90.83 | 22.13× | 33 / 739 | 342.5 / 342.7 |

### Maximum reusing a matching output

Steady milliseconds. The descriptor probe is a separate median of 25
adapter invocations replacing the ctypes function with a Python no-op.
It includes validation, address calculations, table construction and
Python loop overhead. It excludes ctypes marshalling and Rust validation.
It is an indication of potential savings, not a measured batch speedup.

| Shape | SciPy | Original | Require | Adapter | Speedup | Calls | Descriptor probe |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32×64×64 | 3.397 | 3.428 | 0.603 | 0.579 | 5.68× | 32 | 0.039 |
| 64×96×128 | 18.79 | 18.80 | 2.138 | 1.988 | 8.79× | 64 | 0.078 |
| 31×65×97 | 4.293 | 4.244 | 0.695 | 0.736 | 6.10× | 31 | 0.043 |
| 128×256×256 | 227.2 | 228.3 | 12.97 | 13.56 | 17.61× | 128 | 0.158 |
| 256×512×512 | 2057.8 | 2045.1 | 85.59 | 93.09 | 23.89× | 256 | 0.291 |
| 512×16×16 | 3.175 | 3.176 | 2.293 | 2.310 | 1.39× | 512 | 0.605 |

The last row has the same voxel count as the first. Descriptor work alone
is about 26% of adapter time there versus 7% in the first row and 0.3%
on the largest planes. Row length and cache behavior also change. Batch
small planes first. Large planes already amortize much of the overhead.
Small differences between wrapper and adapter in separate processes can
reverse sign and should be treated as measurement variation.

### Threshold with a new Boolean result

Paired values again give original / require, in milliseconds. One native
call per volume. The public class has no output argument. Direct NumPy
and adapter reuse results are recorded separately in the CSV.

| Shape | First | Warm | Steady | Speedup | Mvox/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| 32×64×64 | 0.022 / 0.050 | 0.019 / 0.039 | 0.0077 / 0.0137 | 0.56× | 17096 / 9561 | 86.9 / 87.1 |
| 64×96×128 | 0.081 / 0.084 | 0.075 / 0.114 | 0.0357 / 0.0502 | 0.71× | 22020 / 15660 | 87.8 / 87.8 |
| 31×65×97 | 0.024 / 0.088 | 0.022 / 0.048 | 0.0093 / 0.0177 | 0.53× | 20940 / 11040 | 87.8 / 87.3 |
| 128×256×256 | 1.14 / 2.28 | 0.82 / 1.19 | 0.402 / 0.485 | 0.83× | 20890 / 17310 | 110.5 / 110.8 |
| 256×512×512 | 10.28 / 9.92 | 8.72 / 8.11 | 4.140 / 3.667 | 1.13× | 16210 / 18303 | 278.4 / 278.5 |

The largest apparent win was sensitive to launch variation. Three more
pairs with alternating order gave 4.242 / 4.244, 4.343 / 4.283 and
4.676 / 4.450 ms. Across all four process medians the middle values
were 4.29 / 4.26 ms. At 64×96×128 direct NumPy / adapter took
0.034 / 0.052 ms allocating and 0.030 / 0.044 ms reusing. The class
is worth retaining as a compatibility check for shared mask semantics.

## Allocation, parallelism and other kernels

A separate warmed tracemalloc call includes NumPy data allocations on
this build. Extra traced peak beyond the required result was 752–800
bytes for native threshold and at most 1,444 bytes for native maximum.
Original peaks above payload were 194 and at most 719 bytes respectively.
Reused qim3d maximum needed 573 / 1,236–1,412 traced bytes. For the
largest maximum the input and result each occupy 128 MiB. With a fresh
destination RSS rose about 128 MiB above setup for both routes. Reuse
had already touched that storage and added under 0.1 MiB to peak RSS.
Threshold requires a 64 MiB result there. RSS includes runtime/imports
and allocator effects. Tracing misses arbitrary native allocations. The
source and pointer checks plus the Rust allocation test provide additional
evidence for no copied halo or mask conversion.

On this CPython build PyDLL holds the GIL during each native call.
Independent Python threads cannot run those kernels concurrently. A
compiled adapter should secure borrows and release the GIL around suitable
batches, then benchmark concurrent disjoint calls. Keep the scheduler in
the host. Upstream benchmarks/WINDOWS.md reports 26.15 ms for one Rust
worker and 5.08 ms for eight on 96×256×320 separately owned planes.
Upstream benchmarks/RESULTS.md reports 1.251 ms Rust versus 0.961 ms
qim3d threshold on 256³ with a different intensity distribution. These
are context only. No cross-run speedups were computed.

The private Float32 test used the upstream sweep's 64×96×128 generator,
uniform [-1,1] and asymmetric signed 3³ weights (seed + 3, normalized by
absolute sum). SciPy correlation with zero exterior and the supplied
orientation took 14.76 ms versus 2.369 ms using 64 native plane calls
(6.23×). First calls were 17.51 / 3.03 ms, warm sums 30.12 / 4.84 ms,
throughput 53 / 332 Mvox/s and peak RSS 98.7 / 98.7 MiB with reused
outputs. Maximum absolute errors against Float64 correlation were
2.82e-8 or less and 1.20e-7 or less. Both passed the specified tolerance.
Upstream benchmarks/BINDINGS.md reports 2.919 ms direct Rust and
3.701 ms ctypes in an earlier run. Different launches and builds preclude
inferring binding overhead by subtracting these numbers. No equivalent
public filter was located. Gaussian stays on SciPy pending a binding and
platform-specific rounding checks.

**Decision.** The small private dispatch boundary is suitable for upstream
review. Keep this developer-only loader opt-in until packaged builds,
independent platform measurements and compatibility checks exist.
The current ctypes route is useful for serial dense maximum. The highest
priorities for general use are a supported wheel, batching, and borrowed
stream windows that make physical extent and valid output explicit.
