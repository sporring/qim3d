# Optional TIFF I/O

The separate ChunkProcessing TIFF binding at `3f7f7e7` uses geotiff-rust
`b848415`. It handles TIFF pixels. The public API remains
`qim3d.io.load(path, virtual_stack=False, ..., contains=None, ...)` and
`qim3d.io.save(path, data, replace=False, compression=False, basename=None, sliced_dim=0, ...)`.
Existing metadata handling stays in qim3d. There is no new GIS metadata API
or guarantee that copying pixels preserves GeoKeys or coordinate systems.

## Dispatch contract

Installing `chunkprocessing-tiff` enables [independent discovery](CHUNKPROCESSING_STORAGE.md#independent-storage-discovery).
For source development set `CHUNKPROCESSING_TIFF_LIB` to the matched release
library and put the checkout or its `bindings/python` directory on `PYTHONPATH`.
With neither package nor path, TIFF I/O continues to use tifffile.
`QIM3D_BACKEND=original` bypasses the binding, `auto` uses eligible reads
and `require` rejects broken installations and unsupported requests.
Choose the library once per process. Automatic mode keeps Deflate on
tifffile while upstream investigates codec performance. Strict mode exercises
native Deflate with the default codec level. Both paths must be lossless.

- For eager single files, tifffile identifies one ordinary scalar YX or
  page-first YX series, including simple ImageJ stacks. Every logical plane
  must correspond to one full-resolution physical page in order. Check
  `TiffReader(path).page_info(i)` for every page before decoding. Fill one
  native NumPy result of the series shape and dtype with
  `reader.read_page_into(i, plane)`. Preserve a singleton leading dimension.
- For eager directories keep qim3d's filtering, ambiguity checks and lexical
  order. Preflight all paths as matching single YX images, then call
  `read_stack(paths)`. Return YX for one file. Avoid an intermediate memmap
  and whole-stack copy.
- For new local files use `TiffWriter(path, compression=..., resolution=(1, 1, 1))`
  and `write_page(plane, description=...)` on borrowed source planes. Match
  tifffile's first-page JSON shape and unitless resolution. Accept dense,
  aligned native integer and real scalar images supported by the binding,
  including read-only input. Keep ambiguous RGB shapes on tifffile.
  Directory writes use the same zero-padded names and axis zero. Check all
  destinations before creating any. Each file needs local hard-link support
  for exclusive publication. A stack is not an atomic transaction.
- Preserve tifffile for virtual access, replacement, unsupported slicing,
  layout, dtype or codec, tiled pages, OME, pyramids and complex series.
  Respect the binding's default page and block limits. No repacking. Failures
  during decoding, writing or finalization propagate without a second attempt.

## Local build and verification

With the [installed wheel](CHUNKPROCESSING_WHEEL.md), leave the library
variable unset and run the test and benchmark commands below directly.

With the matching source trees side by side, run from qim3d on macOS.
Keep the build outside both dependencies. A matched release build also
works without either Rust or a local geotiff-rust checkout at runtime.

```sh
export PYTHONPATH="$PWD/../ChunkProcessing${PYTHONPATH:+:$PYTHONPATH}"
build=$(mktemp -d)
cargo build --manifest-path ../ChunkProcessing/tiff/Cargo.toml --release --locked --target-dir "$build"
export CHUNKPROCESSING_TIFF_LIB="$build/release/libchunkprocessing_tiff.dylib"
QIM3D_TEST_TIFF=1 python -m pytest -q tests/io
python -m scripts.benchmark_tiff
```

## Acceptance

Use `QIM3D_TEST_TIFF=1 python -m pytest tests/io/test_chunkprocessing_tiff.py`
with the matched pair. Require actual native calls and exact shape, dtype
and pixel bits against independent tifffile reads, including integer limits,
floating special values, BigTIFF, bundled examples and directories. Check
pointer identity, fallback decisions, partial failures and compatibility
with virtual reads of eligible uncompressed outputs.

## Selection after measuring the public API

The first end-to-end trials below changed the automatic policy. Native
writes lost on every measured workload. Contiguous multipage reads that
need no byte swapping were also slower. Prefer tifffile for both in
`auto`. Retain native trials in `require`, including failure injection.
Automatic reads still cover eligible eager directories, individual planes,
noncontiguous on-disk series and byte-swapped data, excluding Deflate.

## Results on macOS arm64

Tested qim3d `f7229f2` plus this change on Apple M1 with Python 3.12.16,
NumPy 2.5.5, tifffile 2026.11.26 and imagecodecs 2026.11.11. All 104 I/O
tests passed with the binding. Without either native library 72 passed
and 32 native tests skipped. All 909 pages of the six bundled TIFFs
matched the reference. A tagged GeoTIFF test verifies that scale, tie
points and GeoKeys do not affect pixel decoding and are absent from
the newly written scalar TIFF. The broader offline run passed 675 tests
before the last tagged-image test and standalone import check. It excluded
`tests/utils/test_server.py` and `tests/utils/test_doi.py`.

The benchmark alternates the order of `original` and `require` in one
process. Each pair below gives **original / native** times in milliseconds.
Discard the first call, show the second as warm-up and take the median
of seven more calls. Speedup is original divided by native. Check every
pixel, shape and dtype outside the timed interval, using tifffile to
reread each new output. Each read uses the same source file or directory.
Times include public API overhead and file closing, with warm filesystem
caches and no explicit disk synchronization. BLAS and OpenMP thread
counts were set to one. tifffile kept its normal internal worker defaults.

| Workload | Warm-up ms | Median ms | Speedup |
|---|---:|---:|---:|
| Fly read | 2.52 / 4.21 | 2.39 / 4.44 | 0.54× |
| Fly write | 3.31 / 6.78 | 3.38 / 6.80 | 0.50× |
| PackBits read | 17.69 / 7.60 | 19.90 / 6.99 | 2.85× |
| Directory read | 23.67 / 3.68 | 25.33 / 3.68 | 6.88× |
| Directory write | 12.38 / 25.31 | 10.06 / 20.96 | 0.48× |
| Deflate read | 14.11 / 27.35 | 16.19 / 30.28 | 0.53× |
| Deflate write | 45.03 / 207.30 | 51.67 / 222.04 | 0.23× |
| Plane read | 3.44 / 1.88 | 2.01 / 1.99 | 1.01× |
| Plane write | 2.27 / 2.64 | 2.10 / 2.69 | 0.78× |
| Volume read | 2.23 / 2.59 | 2.03 / 2.85 | 0.71× |
| Volume write | 2.04 / 3.84 | 2.73 / 4.28 | 0.64× |
| Large read | 8.66 / 8.66 | 8.90 / 9.31 | 0.96× |
| Large write | 40.98 / 50.04 | 33.83 / 39.15 | 0.86× |

Fly uses the bundled 150 × 256 × 256 UInt8 image. Deflate uses the same
pixels with `compression=True`. Directory uses its first 32 planes as
separate uncompressed files. PackBits uses the 150³ UInt8 fibers example.
Plane, Volume and Large are uncompressed UInt16 ramps of shape 2048²,
64 × 256 × 256 and 24 × 1024 × 1024. The preliminary run also favored
directory and PackBits reads (9.81× and 2.46×). Retest before extending
this policy to other systems or switching codecs.

Directory reads remove the decoded temporary memmap and the subsequent
whole-volume copy. The native interface borrows one plane at a time.
Pointer checks verify direct source and destination access. Codec scratch,
file caches and peak RSS are separate and were not measured in these trials.

## Upstream follow-up

Retest Deflate against the same source after the geotiff-rust change.
For uncompressed volumes, investigate one contiguous read across adjacent
strips or pages and a batched interface that avoids per-page Python calls.
For directory writes, measure staging and hard-link overhead separately
from encoding. Keep exclusive creation and cleanup on failure. Expose a
public buffer eligibility check and matched library loader if the binding
is published. The experimental adapter currently uses the pinned binding's
private validation and library helpers.
