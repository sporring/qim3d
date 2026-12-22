# Installed numerical package trial

Target qim3d `5bb1a48` plus this change on `chunkProcessingBackend`.
ChunkProcessing 0.1.0 at `a26188c89cc9dbf25fc045f110299c30c0837e0b`
is an unpublished candidate. This trial covers numerical operations and FFT.
Storage still uses its own separately configured adapters.
The [fixture snapshot](../tests/fixtures/chunkprocessing/README.md) records
provenance and comparison commands for the four shared test files.

## Contract

- Leave the default `QIM3D_BACKEND=auto` and all public signatures unchanged.
  `original` must bypass discovery. `auto` can fall back before execution.
  `require` reports unavailable builds with RuntimeError and unsupported
  operations with NotImplementedError. Propagate failures after dispatch.
- With no override, lazily import the installed `chunkprocessing` package.
  Let its loader resolve and validate the bundled library. Use the paired
  `chunkprocessing._native` for operations requiring explicit handles.
  Never scan for binaries or add a source directory to the import path.
- An explicit `CHUNKPROCESSING_LIB` selects that development library only.
  Retain `bindings.python._native` from an explicitly configured source
  checkout, including its legacy checks. The wheel's matched adapter can
  also validate an override without a checkout. An invalid override must
  never select the bundled library. Cache discovery by override value.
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
feed=../ChunkProcessing/build/packages/0.1.0
wheel="$feed/chunkprocessing-0.1.0-py3-none-macosx_11_0_arm64.whl"
expected=b9565bed002a6d8bbe17b32f6b02408c7c52e0dd47f2886128ef75a2d04f6298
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
Set `RUN_ID`, `WORKFLOW` (workflow name), `ARTIFACT`, `WHEEL_NAME` and
`WHEEL_SHA256` for the reviewed build. Reject a different SHA even if the
filename matches. If the packaging workflow lands later, explicitly review
and replace the full revision pin for that new candidate.

```sh
repo=sporring/ChunkProcessing
revision=a26188c89cc9dbf25fc045f110299c30c0837e0b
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
assert cp.__version__ == dist.version == "0.1.0"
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

## Local verification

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

## Timing and memory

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

Before enabling that range verify the private surface on each supported
patch or pin the exact tested patch until the public API is available.
Use a 0.1 minor bound because this trial depends on the matched loader,
explicit-handle operations, plan capabilities and sampling validation.
Public whole-array calls are useful as independent smoke tests. They do
not let qim3d select and preflight a particular handle, preserve the
source path's defaults or instrument that same handle throughout the call.
See the [public API requests](CHUNKPROCESSING_REQUIREMENTS.md#public-python-requests-after-the-wheel-trial).

Test CPython 3.12–3.14 on the supported Linux, Windows and macOS targets.
Keep the optional numerical dependency independent of storage packages
and the existing SciPy fallback. To bypass it set `QIM3D_BACKEND=original`.
To test an uninstalled environment remove the package in the isolated
environment, unset all overrides and start a fresh interpreter. Restart
after replacing a library in place or changing a direct package override.
