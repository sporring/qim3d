# Installed numerical package trial

Tested qim3d `b41e739` plus this change on `chunkProcessingBackend`.
Two unpublished candidates share the version 0.1.0 and the same wheel
filename. Only the refreshed `0.1.0-api1` feed exposes Python API revision 1.
Its manifest says `local-working-tree`. The adjacent checkout was at
`646c192` with uncommitted changes. Identify this build by the SHA-256
below. The earlier trial at `a26188c` is recorded separately.
Storage still uses its own separately configured adapters.
The [fixture snapshot](../tests/fixtures/chunkprocessing/README.md) records
provenance and comparison commands for the four shared test files.

## Contract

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

## Future GitHub Actions artifacts

No platform artifact or published package is assumed. Identify the reviewed
packaging workflow, successful run ID, exact platform artifact and expected
wheel checksum first. Use an authenticated GitHub CLI with read access.
[Run metadata](https://cli.github.com/manual/gh_run_view) includes the
head revision, status and conclusion. [Download by run ID and artifact
name](https://cli.github.com/manual/gh_run_download) into a fresh directory.
Set `REVISION` (reviewed full commit containing API revision 1),
`RUN_ID`, `WORKFLOW` (workflow name), `ARTIFACT`, `WHEEL_NAME` and
`WHEEL_SHA256` for the reviewed build. Reject a different SHA even if the
filename matches. The earlier pin
`a26188c89cc9dbf25fc045f110299c30c0837e0b` predates the new interface.

```sh
repo=sporring/ChunkProcessing
revision=${REVISION:?Supply the reviewed 40-character commit SHA}
test "${#revision}" = 40 || exit 1
: "${RUN_ID:?}" "${WORKFLOW:?}" "${ARTIFACT:?}" "${WHEEL_NAME:?}" "${WHEEL_SHA256:?}"
observed=$(gh run view "$RUN_ID" -R "$repo" \
    --json headSha,status,conclusion,workflowName \
    --jq '[.headSha,.status,.conclusion,.workflowName] | join(" ")')
test "$observed" = "$revision completed success $WORKFLOW" || exit 1
gh run download "$RUN_ID" -R "$repo" --name "$ARTIFACT" --dir "$trial/artifact"
wheel=$(python -I - "$trial/artifact" "$WHEEL_NAME" <<'PY'
from pathlib import Path
import sys
matches = [p for p in Path(sys.argv[1]).rglob("*.whl") if p.name == sys.argv[2]]
if len(matches) != 1:
    raise SystemExit("Expected one matching wheel")
print(matches[0])
PY
)
expected=$WHEEL_SHA256
```

Record the repository, workflow, full commit, run ID and attempt, artifact,
wheel name, digest, OS, CPU and interpreter with the results. Keep matching
source and license notices with distributed binaries. The local candidate
was verified separately. An offline dry run accepted the exact revision
and rejected a mismatched revision before download. No live Actions
download was attempted.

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

## API revision 1 verification

Installed the checksum-verified wheel offline into an isolated Python
3.12.16 environment with NumPy 2.5.5 on Apple M1, macOS arm64. Verified
the installed package files against the archive. Tests ran from a separate
qim3d snapshot without a bridge, checkout path, numerical override or Rust
compiler. Only the explicit source test used a copied pair of Python source
modules on `PYTHONPATH` with the matching library selected by path.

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

## Optional dependency decision

Keep the unpublished candidate out of `pyproject.toml`, the lockfile and
the `all` extra. Once the registry name and supported wheels are confirmed,
consider this entry under the existing `[project.optional-dependencies]`.

```toml
chunkprocessing = ["chunkprocessing>=0.1.0,<0.2"]
```

Set the lower bound to the first published version verified to provide
Python API revision 1. The example assumes 0.1.0 meets that condition.
Keep a conservative minor bound until the compatibility policy is known.
Test the [public API contract](CHUNKPROCESSING_REQUIREMENTS.md#public-python-requests-after-the-wheel-trial)
on every supported platform. No runtime operation query is required.

Test CPython 3.12–3.14 on the supported Linux, Windows and macOS targets.
Keep the optional numerical dependency independent of storage packages
and the existing SciPy fallback. To bypass it set `QIM3D_BACKEND=original`.
To test an uninstalled environment remove the package in the isolated
environment, unset all overrides and start a fresh interpreter. Restart
after replacing a library in place. Changing the numerical override to a
different path takes effect on the next selection.
