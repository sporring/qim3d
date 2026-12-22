# Local HDF5 and Zarr v3

## Contract

Target ChunkProcessing `78da364` with its separate HDF5 and Zarr libraries.
Keep `qim3d.io.load(path, virtual_stack=False, dataset_name=None, return_metadata=False, ...)`
and `qim3d.io.save(path, data, replace=False, compression=False, ..., chunk_shape="auto", ...)`.
These are whole-array operations for trusted local files with stable metadata.
No new streaming or Dask API.

### Independent storage discovery

`_storage._binding(name, *, prefer=True)` returns the format adapter and a
strict-mode flag, or `(None, False)` for the host path. Install any subset of
`chunkprocessing-hdf5`, `chunkprocessing-zarr` and [`chunkprocessing-tiff`](CHUNKPROCESSING_TIFF.md).
Each package selects its own bundled library on first use, independently
of the numerical wheel and the other formats. A missing package or a bare
source module without a library path leaves that format on the host even
in strict numerical experiments.

For development, a nonempty `CHUNKPROCESSING_HDF5_LIB`,
`CHUNKPROCESSING_ZARR_LIB` or `CHUNKPROCESSING_TIFF_LIB` selects the exact
library and allows a matching source binding. An empty value disables
that format. Restart Python to change a loaded library. Reject a cached
handle that disagrees with the current override or bundled asset.

`QIM3D_BACKEND=original` bypasses discovery. In `auto`, skip nonpreferred
operations before import and allow fallback during preflight. In `require`,
check actual dispatch for each installed or explicitly configured format.
Strict mode raises `RuntimeError` for broken packages or unavailable libraries and
`NotImplementedError` for layouts rejected by qim3d. The native readers
report unsupported metadata and file errors alike as `OSError` during open.
Strict mode preserves that error. Automatic mode can use the host reader
if this metadata probe fails. No retry follows a transfer or write failure.
The host retains replacement behavior, lazy objects and Dask scheduling.

### HDF5

Keep h5py discovery, dataset selection, names, errors and attribute handling.
Only collect values for metadata when requested. Preserve distinct metadata
arrays and the lifetime of returned virtual datasets. For eager scalar
datasets of rank 2–5 use `Hdf5Reader(path, dataset.name).read_into(zeros, dst)`
with one aligned native C-order output of the selected shape and dtype.
Here zeros is a rank-length tuple of zero coordinates. Native-endian full-width
signed and unsigned integers and Float32/64 qualify. Keep byte-swapped,
compound, virtual, external and unsupported layouts on h5py. Check the
native header against h5py before decoding.

For a new local file enter a context with
`Hdf5Writer(path, "/dataset", shape, dtype, chunks=chunks, deflate=level)`
and call `writer.write(zeros, data)`.
Match contiguous storage or h5py automatic chunks with gzip level 4.
Require bounded, aligned C-order NumPy-owned input. No repacking. The
writer stages the file and publishes by hard link on success. A pre-existing
file must never be replaced by this adapter.

### Zarr

Keep groups, OME interpretation, Zarr v2, virtual arrays, custom array
configurations and Dask on their original paths. For regular local v3 arrays
use `ZarrArray(path)` and `read_chunk_into(index, block)` in logical axis
order. Support positive ranks 1–5, integers, Float32/64 and Complex64/128
with bytes, Zstd or supported Blosc. Missing keys read as the declared fill.
Create a new NumPy store with Python Zarr's v3 defaults and write complete
keys via `ZarrArray(path, access="close").write_chunk(index, block)`.
Skip chunks containing only zero bytes under the default empty-chunk
policy. A negative floating zero or a NaN payload must survive a round trip.

Transfer full C-contiguous blocks by address. Otherwise reuse one nominal
chunk for strided interior slices and padded edge chunks. Copy only logical
extents, filling unused output slots with the declared fill. No whole-volume
conversion or list of keys. Both libraries default to 64 MiB decoded chunks.
Budget codec state, encoded blocks and HDF5 caches separately. Zarr publishes
individual keys. An interrupted store can be incomplete.

### Acceptance

Use independent h5py and Python Zarr reads and writes. Compare exact shapes,
dtypes and bits including integer extrema, signed zeros and NaNs. Exercise
missing keys, padding, strided chunks, metadata and multiple datasets,
virtual objects, unsupported formats, original and strict selection, missing
libraries, pointer reuse and injected failures. Require the public API for
timings against original qim3d. Keep benchmarks separate from pytest.

## Automatic policy after timing

Prefer native gzip HDF5 reads and new gzip HDF5 files. Keep contiguous
HDF5 on h5py. Prefer native raw, native-endian Zarr v3 reads. Keep
Zarr writes and compressed reads on Python Zarr in automatic mode.
Compressed Zarr results depended on the pixels and codec. Strict mode
remains available to exercise all supported paths. Avoid a nominal scratch
chunk as large as the entire volume for an oversized edge block.

## Reproduction

For installed packages, follow the [wheel checks](CHUNKPROCESSING_WHEEL.md)
and run `python -m scripts.benchmark_storage` with both format wheels installed.
The benchmark checks strict availability before timing.

Run from qim3d with the matched ChunkProcessing checkout alongside it.
Build artifacts go to a temporary directory. These examples use macOS.
Use the equivalent shared library filenames for other platforms.

```sh
export PYTHONPATH="$PWD/../ChunkProcessing${PYTHONPATH:+:$PYTHONPATH}"
build=$(mktemp -d)
for format in hdf5 zarr
do
    cargo build --manifest-path "../ChunkProcessing/$format/Cargo.toml" --locked --release --target-dir "$build"
done
export CHUNKPROCESSING_HDF5_LIB="$build/release/libchunkprocessing_hdf5.dylib"
export CHUNKPROCESSING_ZARR_LIB="$build/release/libchunkprocessing_zarr.dylib"
QIM3D_TEST_HDF5=1 QIM3D_TEST_ZARR=1 python -m pytest -q tests/io
python -m scripts.benchmark_storage
```

The Python adapters also work with only the checkout's `bindings/python`
directory on `PYTHONPATH`. Each adapter caches a single library per process.
No compiler or extra dependency is required to use the original backends.

## Compatibility results

All 138 I/O tests passed with the numerical, TIFF, HDF5 and Zarr libraries
configured. Without native libraries, 74 passed and 64 opt-in cases skipped.
The broader offline run passed 708 tests before the final two sparse
floating-point cases and bytewise fill fix. It excluded the server and DOI
network modules. The final I/O run includes those two regression cases.

A separate deterministic cross-check exercised 128 combinations across
ranks 2–5. It used the real integer and floating types in contiguous HDF5,
gzip HDF5 and Zarr, plus both complex types in Zarr. Original and strict
writers produced matching shapes, dtypes, chunk grids and compression
settings. Opposite-backend reads and independent reads matched input bits.
The fixture used seed 42, random bytes and explicit floating special values.

## Public API measurements

Tested qim3d `9e7db5b` plus this change on Apple M1, macOS arm64, Python
3.12.16, NumPy 2.5.5, h5py 3.16.0 and Zarr 3.4.2. The benchmark alternates
`original` and `require` in one process, times the entire public call,
discards the first pair and reports the second pair as warm-up. Medians use
the next five runs. Read the same files, create fresh outputs, then independently
check every result outside the timed interval. No cache purge or fsync.
One application thread issues synchronous requests. Native codecs target one
worker. Python Zarr keeps its normal concurrency. Peak RSS was not measured.

Each cell gives **original / native** milliseconds. Speedup divides original
by native. The UInt16 ramp measures 64 × 96 × 128. Fly is the bundled
150 × 256 × 256 UInt8 scan. Plain HDF5 is contiguous. Gzip uses h5py's
automatic chunk shape. Zarr uses Python's default Zstd store except for
raw read fixtures created with `compressors=None`.

| Workload | Warm-up ms | Median ms | Speedup |
|---|---:|---:|---:|
| UInt16 HDF5 read | 0.65 / 1.05 | 0.80 / 0.93 | 0.86× |
| UInt16 HDF5 write | 0.95 / 1.85 | 1.08 / 1.55 | 0.70× |
| UInt16 gzip read | 7.59 / 6.40 | 7.46 / 6.73 | 1.11× |
| UInt16 gzip write | 24.56 / 25.94 | 26.98 / 26.74 | 1.01× |
| UInt16 Zarr read | 2.89 / 0.86 | 3.21 / 0.95 | 3.39× |
| UInt16 Zarr write | 5.92 / 7.72 | 5.25 / 8.36 | 0.63× |
| UInt16 raw Zarr read | 1.91 / 0.69 | 1.84 / 0.96 | 1.93× |
| Fly HDF5 read | 2.87 / 2.48 | 2.61 / 2.72 | 0.96× |
| Fly HDF5 write | 3.38 / 3.76 | 3.31 / 3.57 | 0.93× |
| Fly gzip read | 42.71 / 27.52 | 43.58 / 26.59 | 1.64× |
| Fly gzip write | 291.60 / 526.45 | 293.24 / 264.21 | 1.11× |
| Fly Zarr read | 15.44 / 19.18 | 16.85 / 23.31 | 0.72× |
| Fly Zarr write | 67.24 / 197.24 | 73.91 / 143.40 | 0.52× |
| Fly raw Zarr read | 16.35 / 7.44 | 10.89 / 5.25 | 2.08× |

Additional reads of the fly scan and leading subsets used seven layouts
with 3–32 keys. Raw reads ranged from 1.70× to 3.28×. Zstd reads ranged
from 0.56× to 0.97×. The UInt16 ramp compresses unusually well, so its
3.39× result alone would be a poor reason to enable all Zstd reads.

## Follow-up for ChunkProcessing

- Separate unsupported metadata from I/O errors at open, for example with
  `NotImplementedError` for unsupported layouts. Verify that missing files
  and corruption still raise `OSError`. This would let hosts distinguish
  compatibility fallback from unexpected failures before allocating pixels.
- Consider a native `ZarrArray.read_into(dst)` and `write(src)` for whole
  dense arrays in logical order. Reuse the current dtype and rank contract,
  borrow packed chunks directly and bound gather/scatter scratch to one
  decoded chunk. Test missing keys, sparse zero writes, partial edges, signed
  zero, NaN payloads, byte order and failure cleanup. Benchmark raw, Zstd
  and Blosc on real image data before adding parallelism.
- Keep host control of new-store metadata, lazy access and replacement.
  The trial depends on private library loaders and h5py's chunk heuristic.
  Recheck both before packaging or changing the supported version range.
