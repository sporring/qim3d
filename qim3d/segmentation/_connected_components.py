import numpy as np

from qim3d import _spatial


class LabeledVolume:
    def __init__(self, labels: np.ndarray):
        self._initialize(labels, labels.max())

    def _initialize(self, labels, count):
        self.labels = labels
        self.shape = labels.shape
        self._sizes = None
        self._count = count

    @property
    def sizes(self) -> np.ndarray:
        """Returns the sizes of the labels."""
        if self._sizes is None:
            self._sizes = np.bincount(self.labels.ravel())
        return self._sizes

    def __len__(self) -> int:
        """Number of non-background labels"""
        return self._count

    def filter_by_size(self, min_size: int = None, max_size: int = None) -> np.ndarray:
        """
        Extract a labels volume where only the labels with size within the chosen range are kept.

        Args:
            min_size: Lower bound of the range. Default value of None does not set a lower bound.
            max_size: Upper bound of the range. Default value of None does not set an upper bound.
        """
        keep = np.zeros(len(self) + 1, dtype=bool)
        for i, size in enumerate(self.sizes[1:], start=1):
            if (min_size is None or size >= min_size) and (
                max_size is None or size <= max_size
            ):
                keep[i] = True
        mapping = np.arange(len(keep))
        mapping[~keep] = 0
        return mapping[self.labels]

    def filter_by_largest(self, n: int = 1) -> np.ndarray:
        """Extract a labels volume where only the largest (by size) n labels are kept."""
        keep = np.zeros(len(self) + 1, dtype=bool)
        largest_indices = np.argsort(self.sizes[1:])[-n:] + 1
        keep[largest_indices] = True
        mapping = np.arange(len(keep))
        mapping[~keep] = 0
        return mapping[self.labels]

    def sizes_histogram(self) -> None:
        """Plot the distribution of the sizes of the labels."""
        import matplotlib.pyplot as plt

        vals = self.sizes[1:]
        bins = np.logspace(np.log10(vals.min()), np.log10(vals.max()), 50)
        plt.hist(vals, bins=bins, edgecolor="white", color="orange")
        plt.xscale("log")
        plt.xlabel("Size (number of pixels)")
        plt.ylabel("Frequency")
        plt.title("Histogram over the label sizes")
        plt.show()


class ConnectedComponents(LabeledVolume):
    def __init__(self, vol: np.ndarray, connectivity: int = 1):
        """
        Initializes a ConnectedComponents object.

        Args:
            vol (np.ndarray): Volume to compute connected components on.
            connectivity (int, optional): Controls the squared distance of connectivity. Can range from 1 to 3.

        """
        # This public API historically supplies a 3D connectivity structure.
        if getattr(vol, "ndim", 3) != 3:
            raise RuntimeError("structure and input must have equal rank")
        labels, count = _spatial.label(vol, connectivity)
        if labels.size:
            self._initialize(labels, count)
        else:
            super().__init__(labels)  # Preserve the empty reduction error.

    def get_cc(self, index: int | None = None, crop: bool = False) -> np.ndarray:
        """
        Get the connected component with the given index, if index is None selects all components.

        Args:
            index (int): The index of the connected component.
                            If none returns all components.
                            If 'random' returns a random component.
            crop (bool): If True, the volume is cropped to the bounding box of the connected component.

        Returns:
            np.ndarray: The connected component as a binary mask.

        """
        if index == "random":
            index = np.random.randint(1, len(self) + 1)
        if index is not None:
            assert 1 <= index <= len(self), (
                "Index out of range. Needs to be in range [1, cc_count]."
            )
        labels = self.labels
        if crop:
            labels = labels[self.get_bounding_box(index)[0]]
        return labels if index is None else labels == index

    def get_bounding_box(self, index: int | None = None) -> list[tuple]:
        """
        Get the bounding boxes of the connected components.

        Args:
            index (int, optional): The index of the connected component. If none selects all components.

        Returns:
            list: A list of bounding boxes.

        """

        if index:
            assert 1 <= index <= len(self), "Index out of range."
        return _spatial.boxes(self.labels, index)


def connected_components(
    volume: np.ndarray, connectivity: int = 1
) -> ConnectedComponents:
    """
    Identifies and labels discrete objects (connected components) in a binary volume.

    This function groups adjacent non-zero voxels into distinct clusters, assigning a unique integer ID to each detected object. It is a fundamental tool for segmentation analysis, allowing you to count particles, filter noise (by removing small isolated spots), or extract specific regions of interest based on their size.

    It returns a specialized `ConnectedComponents` object that provides convenient methods to:

    * **Filter** objects by size (voxel count).
    * **Extract** specific components or their bounding boxes.
    * **Analyze** the distribution of object sizes via histograms.

    Args:
        volume (np.ndarray): The binary input volume (boolean or integer) where non-zero values represent the foreground objects.
        connectivity (int, optional): Defines which neighbors are considered "connected".

            * **1**: Faces only (6-connectivity in 3D). Closest packing.
            * **2**: Faces and edges (18-connectivity in 3D).
            * **3**: Faces, edges, and corners (26-connectivity in 3D). Loose packing.

    Returns:
        cc (ConnectedComponents):
            A wrapper object containing the labeled volume. It supports methods like `filter_by_size()`, `filter_by_largest()`, and `sizes_histogram()`.

    Example:
        ```python
        import qim3d

        vol = qim3d.examples.cement_128x128x128
        binary = qim3d.filters.gaussian(vol, sigma=2) < 60
        cc = qim3d.segmentation.connected_components(binary)
        color_map = qim3d.viz.colormaps.segmentation(len(cc), style='bright')
        qim3d.viz.slicer(cc.labels, slice_axis=1, colormap=color_map)
        ```

    Example: Show the largest connected components
        ```python
        import qim3d

        vol = qim3d.examples.cement_128x128x128
        binary = qim3d.filters.gaussian(vol, sigma=2) < 60
        cc = qim3d.segmentation.connected_components(binary)
        filtered = cc.filter_by_largest(5)

        color_map = qim3d.viz.colormaps.segmentation(len(cc), style='bright')
        qim3d.viz.volumetric(filtered, colormap=color_map, constant_opacity=True)
        ```

    Example: Filter the connected components by size
        ```python
        import qim3d

        vol = qim3d.examples.cement_128x128x128
        binary = qim3d.filters.gaussian(vol, sigma=2) < 60
        cc = qim3d.segmentation.connected_components(binary)

        # Show a histogram of the distribution of label sizes
        cc.sizes_histogram()

        # Based on the histogram, choose a range of sizes
        filtered = cc.filter_by_size(min_size=1e2, max_size=2e2)

        color_map = qim3d.viz.colormaps.segmentation(len(cc), style='bright')
        qim3d.viz.volumetric(filtered, colormap=color_map, constant_opacity=True)
        ```
    """
    cc = ConnectedComponents(volume, connectivity)
    return cc
