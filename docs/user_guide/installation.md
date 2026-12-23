# Installation

## Create environment

Creating a `conda` environment is not required but recommended.

??? info "Miniconda installation and setup"

    [Miniconda](https://docs.anaconda.com/free/miniconda/index.html) is a free minimal installer for conda.

    Here are some quick instructions to help you set up the latest Miniconda installer for your system:

    === "Windows"

        The easiest way to install Miniconda on Windows is through the graphical interface installer. Follow these steps:

        1. Download the installer [here](https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe).
        2. Run the installer and follow the on-screen instructions.
        3. When the installation finishes, open `Anaconda Prompt (miniconda3)` from the Start menu.


    === "macOS"

        The easiest way to install Miniconda on macOS is through the graphical interface installer. Follow these steps:

        1. Download the correct installer for your processor version. If you are unsure about your version, check [here](https://support.apple.com/en-us/116943).
            - For Intel processors, download [x86](https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.pkg)
            - For Apple Silicon (M1/M2/M3 etc) processors, download [arm64](https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.pkg)

        2. Run the installer and follow the on-screen instructions.

    === "Linux"
        These four commands quickly and quietly install the latest 64-bit version of the installer and then clean up after themselves. To install a different version or architecture of Miniconda for Linux, change the name of the `.sh` installer in the `wget` command.

        ```bash
        mkdir -p ~/miniconda3
        wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
        bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
        rm -rf ~/miniconda3/miniconda.sh
        ```

        After installing, initialize your newly-installed Miniconda. The following commands initialize for bash and zsh shells:

        ```bash
        ~/miniconda3/bin/conda init bash
        ~/miniconda3/bin/conda init zsh
        ```
Once you have `conda` installed, open your terminal and create a new enviroment:

    conda create -n qim3d python=3.12

After the environment is created, activate it by running:

    conda activate qim3d

Remember, if you chose to create an environment to install `qim3d`, it needs to be activated each time before using the library.

## Install using `pip`

The latest stable version can be simply installed using `pip`. Open your terminal and run:

    pip install qim3d

After completing the installation, you can verify its success by running one or both of the following commands:

    qim3d

or:

    pip show qim3d

If either command displays information about the qim3d library, the installation was successful.

## Optional dependencies

`qim3d` includes some features that require additional Python packages. These are not installed by default, keeping the base library lightweight.

You can install optional dependencies for specific features:

| Feature | Optional dependency | Install command |
|---------|-------------------|----------------|
| Deep-learning / model training | `torch`, `torchvision`, `torchinfo`, `monai` | `pip install qim3d[deep-learning]` |

!!! note
    If a deep-learning dependency is missing, `qim3d` will show an `ImportError` with installation instructions.

### Optional ChunkProcessing backend

From the root of this qim3d checkout, choose one command to install
qim3d with the precompiled [ChunkProcessing 0.1.0 wheels](https://pypi.org/project/chunkprocessing/0.1.0/).

```sh
python -m pip install ".[chunkprocessing]"      # Numerical operations and FFT
python -m pip install ".[chunkprocessing-all]"  # Also TIFF, Zarr and HDF5
```

To add selected formats to an existing installation of this branch, use
for example `python -m pip install "chunkprocessing[tiff,zarr]==0.1.0"`.
The wheels support macOS 11+ on Apple Silicon and Intel, Windows x64 and
Linux x64 with glibc 2.35+. They are separate from `qim3d[all]`.

The default `QIM3D_BACKEND=auto` uses compatible native operations
and keeps existing implementations available for fallback. Set
`QIM3D_BACKEND=original` to disable native dispatch. No changes to Python
calls, library paths or compiler setup are needed.

!!! note "Installing qim3d And CIL In The Same Environment"

    `CIL` is an open-source Python framework for tomographic imaging, and is often used together with `qim3d`. To install both packages in the same environment, create and activate a new environment, then run:

    ```bash
    conda install -c conda-forge -c ccpi cil=26.0.0 && pip install qim3d
    ```

    This installs CIL first, and then qim3d. The installation order is important: `CIL` must be installed before `qim3d` to avoid package conflicts.


## Troubleshooting

Here are some solutions for commonly found issues during installation and usage of `qim3d`.

### Get the latest version

The library is under constant development, so make sure to keep your installation updated:

    pip install --upgrade qim3d
