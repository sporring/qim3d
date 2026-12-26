"""Build the developer backend and run Python with its matching source bindings."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root.parent / "ChunkProcessing")
    parser.add_argument(
        "--target-dir", type=Path, default=root / "build" / "chunkprocessing-target"
    )
    parser.add_argument(
        "--storage", action="store_true", help="Also build TIFF, Zarr and HDF5"
    )
    parser.add_argument(
        "python_args", nargs=argparse.REMAINDER, help="-- script.py or -- -m pytest ..."
    )
    args = parser.parse_args()
    command = args.python_args
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("supply a Python command after --")
    source = args.source.resolve()
    target = args.target_dir.resolve()
    if not (source / "bindings/python/chunkprocessing.py").is_file():
        parser.error(f"Missing ChunkProcessing checkout at {source}")
    if target.is_relative_to(source):
        parser.error("--target-dir must be outside ChunkProcessing")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(source), env.get("PYTHONPATH")))
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("QIM3D_TEST_WHEEL", None)
    env["QIM3D_TEST_NATIVE"] = "1"
    components = ["ffi"]
    if args.storage:
        components.extend(("tiff", "zarr", "hdf5"))
    for name in components:
        core = name == "ffi"
        manifest = source / "Cargo.toml" if core else source / name / "Cargo.toml"
        build = [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            str(manifest),
            "--target-dir",
            str(target),
        ]
        if core:
            build.extend(("-p", "chunkprocessing-ffi"))
        else:
            env[f"QIM3D_TEST_{name.upper()}"] = "1"
        subprocess.run(build, check=True)
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        stem = f"chunkprocessing_{name}"
        asset = f"{stem}.dll" if os.name == "nt" else f"lib{stem}{suffix}"
        key = "CHUNKPROCESSING_LIB" if core else f"CHUNKPROCESSING_{name.upper()}_LIB"
        env[key] = str((target / "release" / asset).resolve(strict=True))

    return subprocess.call([sys.executable, "-B", *command], env=env)


if __name__ == "__main__":
    sys.exit(main())
