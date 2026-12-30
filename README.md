# Quantitative Imaging in 3D

<img src="docs/assets/qim3d-logo.png" alt="qim3d logo" style="width:384px">

[![PyPI version](https://badge.fury.io/py/qim3d.svg)](https://badge.fury.io/py/qim3d)
[![Downloads](https://static.pepy.tech/badge/qim3d)](https://pepy.tech/project/qim3d)

The `qim3d` (kɪm θriː diː) library is designed to make it easier to work with 3D imaging data in Python. It offers a range of features, including data loading and manipulation, image processing and filtering, visualization of 3D data, and analysis of imaging results.

You can easily load and process 3D image data from various file formats, apply filters and transformations to the data, visualize the results using interactive plots and 3D rendering, and perform quantitative analysis on the images.

Documentation available at https://docs.qim.dk/qim3d/

For more information on the QIM center visit https://qim.dk/

## Installation

`qim3d` is distributed via [pypi](https://pypi.org/project/qim3d/) and can be installed easily with several methods.  
**Choose one of the methods below**:

```sh
# pip
pip install qim3d
```

```sh
# conda
conda create -n myqim3d python=3.14
conda activate myqim3d
pip install qim3d
```

```sh
# uv
uv add qim3d
```

```sh
# pixi
pixi add --pypi qim3d
```

See the [installation guide](https://docs.qim.dk/qim3d/user_guide/installation/) for more options and troubleshooting.
Use `qim3d[all]` for the optional deep-learning dependencies.

### Optional ChunkProcessing backend

This branch targets the [ChunkProcessing development source](https://github.com/sporring/ChunkProcessing/tree/7942d177ed22b37108e43fc3a94e5846b8cb9742).
With a matching checkout in `../ChunkProcessing` and stable Rust installed,
run an existing script from the qim3d root using

```sh
uv run --locked --no-default-groups python -m scripts.run_chunkprocessing -- my_script.py
```

The runner builds the release library and selects the matching Python
bindings for that process. Alternatively, install a matching developer
wheel (`0.2.0.dev1`, numerical API revision 11 or later) without Rust. The published
0.1.0 numerical wheel is too old for this branch.
See the [development guide](docs/CHUNKPROCESSING_WHEEL.md) for storage,
testing and local wheels.

`qim3d` follows the [SPEC-0](https://scientific-python.org/specs/spec-0000/) recommendation for supported Python versions, currently: Python 3.12 – 3.14.

## Examples

### Interactive volume slicer

```python
import qim3d

vol = qim3d.examples.bone_128x128x128
qim3d.viz.slicer(vol)
```
![viz slicer](docs/assets/screenshots/viz-slicer.gif)

### Line profile

```python
import qim3d

vol = qim3d.examples.bone_128x128x128
qim3d.viz.line_profile(vol)
```
![line profile](docs/assets/screenshots/viz-line_profile.gif)

### Threshold exploration
```python
import qim3d

# Load a sample volume
vol = qim3d.examples.bone_128x128x128

# Visualize interactive thresholding
qim3d.viz.threshold(vol)
```
![threshold exploration](docs/assets/screenshots/interactive_thresholding.gif)



### Synthetic data generation

```python
import qim3d

# Generate synthetic collection of volumes
num_volumes = 15
volume_collection, labels = qim3d.generate.volume_collection(num_volumes=num_volumes)

# Visualize the collection
qim3d.viz.volumetric(volume_collection)
```
![synthetic collection](docs/assets/screenshots/synthetic_collection_default_rotation.gif )

### Structure tensor analysis

```python
import qim3d

vol = qim3d.examples.fibers_150x150x150
val, vec = qim3d.processing.structure_tensor(vol, visualize=True, axis=1)
```
![structure tensor](docs/assets/screenshots/structure_tensor_visualization_fibers.gif)

## Contributing

Please see the [Contributor Guide](/CONTRIBUTING.md).

## Support

The development of the `qim3d` is supported by the Infrastructure for Quantitative AI-based Tomography **QUAITOM** which is supported by a Novo Nordisk Foundation Data Science Programme grant (Grant number NNF21OC0069766).

<img src="https://novonordiskfonden.dk//app/uploads/NNF-INT_logo_tagline_blue_RGB_solid.png" alt="NNF" style="width:256px">
