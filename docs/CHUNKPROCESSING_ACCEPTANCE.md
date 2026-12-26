# ChunkProcessing 0.1.0 Python consumer acceptance

This is the historical acceptance record for the published release. For
current builds use the [developer installation](CHUNKPROCESSING_WHEEL.md#development-installation).

## Public release on PyPI

On 23 December 2026 all four public packages
were available at 0.1.0. All 16 wheel digests in PyPI metadata matched
the corresponding files from Actions run 51168803403. On macOS arm64,
pip downloaded the four wheels directly from PyPI. A fresh Python 3.12.16
environment installed the locked `chunkprocessing-all` extra with uv.
All installed package files and the selected native libraries matched the
pip downloads byte for byte. The numerical binding reported API revision 1.

With all four PyPI packages installed, the broader offline suite passed
728 tests with 84 warnings, matching the Actions candidate. It excluded
the server and DOI modules as before. The new manual workflow command
also passed all 439 selected tests locally. No library overrides or
ChunkProcessing checkout were on the import path for these checks.

The numerical-only extra passed all 253 required-native tests and all 388
automatic-dispatch checks, matching the candidate. A separate run without
ChunkProcessing passed 138 checks and skipped 322 opt-in cases across the
automatic-dispatch and storage selections. In that environment, installing
`.[chunkprocessing]` with pip from the downloaded wheels added only the
core package. Installing `.[chunkprocessing-all]` then added the three
format packages.

A separate source development check paired the matching Python bindings at `c2be85e`
with relocated copies of the four released libraries. All four source
adapters took precedence over installed wheels when given explicit paths.
All 270 selected native filter, storage and translation tests passed.
This exercised source selection without recompiling Rust.

Locked runtime installation dry runs with Python 3.12 selected all four
packages for Windows x64, Linux x64 (glibc 2.35) and both macOS architectures.
The existing test group additionally requires PyTorch 2.15.0, whose macOS
wheel targets Apple Silicon on macOS 14+. Intel macOS can resolve the
runtime extra but cannot install that test group. Linux, Windows, Intel
macOS and other Python versions still need consumer execution tests.

## Candidate and scope

Tested qim3d `4a23398` on Apple M1, macOS arm64, CPython 3.12.16.
The supplied identifiers are [run 51168803403](https://github.com/sporring/ChunkProcessing/actions/runs/51168803403)
and [artifact 17599515592](https://github.com/sporring/ChunkProcessing/actions/runs/51168803403/artifacts/17599515592).
The downloaded ZIP has SHA-256
`de229229b88dd73164e3f374d9a00ead26f1aaef602942b34afe00bc77d85ac3`.
Its `REVISION` matched `a2dbb1c6d888d6dc5ef4b95ac967d90e5d98e9f7`.
The manifest matched the complete extracted file set and all 22 SHA-256
checks passed before installation. Run and artifact IDs were supplied with
the download. The local manifest verifies integrity. It cannot authenticate
the source of the ZIP independently.

All tested wheels have version 0.1.0 and tag `py3-none-macosx_11_0_arm64`.
The local builds with the same filenames were excluded from installation.

| Distribution | Downloaded wheel SHA-256 |
|---|---|
| chunkprocessing | `a88278eb5fac412ebf0e93f0b845252a8dd3f503d211f9f92ee1e29ad19d2eab` |
| chunkprocessing-tiff | `a3e8c0453df22b3732bc69e10efa122205468b1082e4c3c9d19fe1722ccd682a` |
| chunkprocessing-zarr | `6b7912f847bfd1f2c643309b18ef65213f4d5179875d0ed9a032b99b93be7832` |
| chunkprocessing-hdf5 | `b78ee16a44392d3bc75bd563e5292a720a4c5cb7d99ce17a8da0c83a9127d6ff` |

Installed each candidate directly from the verified feed with indexes
disabled. All installed module files and native libraries matched the
wheel entries byte for byte. All four Mach-O libraries were arm64 and
passed `codesign --verify --strict`. The binaries declare macOS 11.0
as the deployment target. Their dynamic dependencies are system libraries.
All five Python binding modules matched the accompanying source ZIP.
Each loader selected the library inside its own installed package.
The numerical package reported `API_REVISION == 1`
and repeated `open_backend()` calls returned the same object. Each wheel
included LICENSE and NOTICE.txt.

## Core release

The core wheel worked with NumPy 2.5.5 as the only other installed
distribution. Read-only UInt16 maximum and threshold produced exact
results in the supplied destinations, including canonical Boolean bytes.
Dependency checks passed in the minimal, core consumer and four-wheel
environments. An offline resolver accepted `chunkprocessing==0.1.0` from
a core-only feed. The wheel declares optional extras for TIFF, Zarr and
HDF5, each pinned to 0.1.0. Requesting the extras individually and
together failed against the core-only feed and resolved against the
complete feed. The public release now includes all matching 0.1.0 wheels.

Two fresh consumer environments used qim3d's frozen test dependencies,
including NumPy 2.5.5, SciPy 1.18.1, h5py 3.16.0, tifffile 2026.11.26
and Zarr 3.4.2. All 73 qim3d Python files matched the repository. Tests
ran against installed, non-editable qim3d from a separate test directory.
Normal runs used no source checkout on the import path, bridge, library
override or locally built ChunkProcessing binary.

| Selection | Core only | All four installed | Previous local API 1 |
|---|---:|---:|---:|
| Required native | 253 passed | 253 passed | 253 passed |
| Automatic dispatch | 388 passed | 388 passed | 388 passed |
| Installed wheel tests | 13 passed | 13 passed | 13 passed |
| Buffers and translation | 45 passed | 45 passed | 45 passed |
| Before core installation | 130 passed, 258 opt-in skips | — | 130 passed, 258 opt-in skips |

Selections overlap. The [wheel procedure](CHUNKPROCESSING_WHEEL.md)
lists the test selections. Existing fixtures, pointer checks, numerical
tolerances, call counts and allocation limits were unchanged.

The broader core-only offline run passed 659 tests with 64 opt-in
storage skips and 83 warnings. The pre-revision local run passed 654
with the same skips and warnings. Five additional API revision 1 wheel
checks account for the difference. Warning categories and affected tests
matched the earlier log. Both runs excluded the server and DOI tests.

### Failure handling

The wheel tests exercised simulated ABI 99 and incomplete ABI 1, an
unknown API revision, failed selection followed by recovery, relocation
and errors after dispatch. In separate processes, withholding the installed
numerical asset, supplying an empty or missing path, and selecting the
incompatible TIFF binary each produced an error in required mode without
changing the output sentinel. Automatic mode reused the supplied output
and matched original qim3d exactly. Restored and reverified the assets
after the negative checks.

## Storage discovery

Direct calls with all override variables unset passed 30 bidirectional
cases. Each format covered UInt16, UInt64, Int64, Float32 and Float64,
with and without compression, on a read-only 5 × 13 × 17 array.
Inputs included integers beyond 2⁵³, negative zero, infinities and NaNs.
Checks compared dtype, shape and bytes with tifffile, h5py and Zarr,
including HDF5 subregions and partial edge chunks in Zarr.

**Before the change**, qim3d `4a23398` failed the opt-in suite without overrides.
With all four wheels installed and the three storage test switches enabled,
61 failed and 28 passed in the combined storage and translation selection.
The private adapters in `qim3d/io/_tiff.py` and `qim3d/io/_storage.py`
returned before importing the package when the corresponding library
variable was absent. This bypassed native calls, strict rejection and
injected transfer failures. The same selection passed all 89 tests in a
separate diagnostic process with only the three storage paths set to the
verified wheel assets, matching the previous explicit-path baseline.

**After the qim3d discovery change**, the same 89 checks passed with all
library variables unset, along with five new discovery checks. All 94
also passed with a non-editable install of the updated qim3d and the four
Actions wheels. All 73 qim3d Python files matched the working tree. The installed
ChunkProcessing files and loaded binaries matched the wheel contents.

| Follow-up on Python 3.12.16, macOS arm64 | Passed | Skipped |
|---|---:|---:|
| All four wheels, storage and translation, no overrides | 94 | 0 |
| All four wheels, broader offline suite, no overrides | 728 | 0 |
| Same selection with explicit paths to the three format libraries | 94 | 0 |
| Numerical wheel alone, all I/O tests | 79 | 64 |
| TIFF wheel alone, storage tests | 40 | 32 |
| HDF5 wheel alone, storage tests | 23 | 49 |
| Zarr wheel alone, storage tests | 25 | 47 |

The offline run used the same server and DOI exclusions as the core run.
It passed all 659 earlier checks, the 64 previously skipped storage checks
and five new checks. Of 84 warnings, the additional warning came from
tifffile's future interpretation of a three-plane image in the fallback test.

The single-format runs installed no numerical wheel. Skips corresponded
to formats left out of each run. Two separate development checks paired
the candidate's source bindings with explicit paths to the wheel binaries.
All 72 storage tests passed with both the `bindings.python` namespace and
standalone imports.

Separate checks for each format used a
missing path, the incompatible numerical library and a relocated matching
library. Removing a relocation override after loading it correctly raised
in strict mode and selected the host in automatic mode. Both benchmark
scripts completed their equality checks with the wheels and stopped
before timing when the required format wheels were absent. Concurrent
workloads preclude using these timings to change dispatch preferences.
See the [selection contract](CHUNKPROCESSING_STORAGE.md#independent-storage-discovery)
for the handling of absent and broken packages, overrides and fallback.

## Performance under concurrent load

StackProcessing ran in parallel on the same host. Treat these speedups
as indicative. They are unsuitable for deciding whether the new build
regressed in absolute time. Both qim3d's original implementation and the
native path slowed relative to the [local API revision 1 trial](CHUNKPROCESSING_WHEEL.md#speed-relative-to-original-qim3d).
Repeat on an idle host before setting a performance gate.

The single-worker comparison used 64 × 96 × 128 read-only UInt16 inputs,
allocating each filter output. The original filter control came from
qim3d `6bebbc4`. Translation used Float32 and the NumPy reference.
Three independent runs each alternated execution order, discarded two
warm-up rounds and took the median of ten rounds. Each threshold round
averaged 50 calls. The table shows medians across the three runs for each
time column and for the paired original-to-native ratios. The reported
speedup can therefore differ from the ratio of the two time columns.

| Operation | Original ms | Native warm-ups ms | Native ms | Candidate speedup (range) | Local speedup |
|---|---:|---:|---:|---:|---:|
| Threshold | 0.03868 | 0.05673, 0.05217 | 0.05100 | 0.78× (0.75–0.80) | 0.78× |
| Maximum 3³ | 32.098 | 0.824, 0.733 | 0.805 | 39.38× (39.05–40.16) | 40.27× |
| Minimum 3³ | 31.483 | 0.800, 0.715 | 0.761 | 41.02× (39.94–41.38) | 41.87× |
| Median 3³ | 462.399 | 29.222, 29.566 | 29.551 | 15.26× (15.12–15.65) | 15.14× |
| Gaussian σ = 1 | 17.612 | 6.393, 6.360 | 6.372 | 2.73× (2.73–2.76) | 2.76× |
| Translation | 20.072 | 18.531, 18.347 | 18.329 | 1.10× (1.08–1.12) | 1.18× |

All five full filter outputs agreed exactly on these inputs. The filters
each made one native call. Translation verified the expected displacement,
two forward FFTs and a consuming inverse. Threshold remained slower than
NumPy, consistent with the earlier result. The translation speedup was
smaller in all three sessions. These runs cannot separate build effects
from load. No local ChunkProcessing build was used as a control.

### Memory and call overhead

| Operation | Peak traced bytes with new output | Peak traced bytes with reused output |
|---|---:|---:|
| Threshold | 787,303 | No output parameter |
| Maximum | 1,574,390 | 1,430 |
| Minimum | 1,574,390 | 1,430 |
| Median | 1,575,018 | 2,010 |
| Gaussian | 1,623,754 | 50,794 |

A UInt16 output occupies 1,572,864 bytes. Reused maximum had the same
1,430-byte peak as the local revision 1 wheel. In its isolated process
the RSS high-water mark went from 74.08 to 74.23 MiB and initial selection
took 22.60 ms. Translation peaked at 6.17 MiB traced versus 21.33 MiB for
NumPy, unchanged from the local trial. Tracing covers Python and tracked
array storage. It does not account for every native allocation. The pointer
and allocation checks found no new full-image copy or cast.

To avoid compiling a timing stub, the separate dispatch probe used the
actual bundled maximum kernel and reused the same output. On 1 × 1 × 3
input the median was 11.09 µs via the bound package method and 33.29 µs
via qim3d. On 32 × 64 × 64 input the two medians were 251.26 and
251.33 µs. At 64 × 96 × 128 the order reversed under load. These measure
the entire call, including native work. They cannot establish a precise
per-call overhead or be compared directly to the historical no-op probe.
