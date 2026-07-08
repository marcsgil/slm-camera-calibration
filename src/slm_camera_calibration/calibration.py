from dataclasses import dataclass
from os import PathLike
import h5py
import numpy as np
import slmcontrol
from typing import Tuple


@dataclass(frozen=True)
class SimilarityTransform:
    """Similarity transform in ``(y, x)`` coordinate order."""

    matrix: np.ndarray
    offset: np.ndarray

    def inverse(self):
        """Return the inverse transform."""
        matrix = np.linalg.inv(self.matrix)
        return SimilarityTransform(matrix=matrix, offset=-matrix @ self.offset)


@dataclass(frozen=True)
class CalibrationResult:
    """Fitted transform and the measurements from which it was derived."""

    transform: SimilarityTransform
    source_points: np.ndarray
    measured_points: np.ndarray
    output_shape: Tuple[int, int]
    images: np.ndarray | None = None

    def save(self, path: str | PathLike[str], *, include_images: bool = True):
        """Save the calibration to a versioned HDF5 file.

        Parameters
        ----------
        path : path-like
            Destination HDF5 file. An existing file is replaced.
        include_images : bool, default True
            Save the raw acquisition images when they are available.
        """
        with h5py.File(path, "w") as file:
            file.attrs["schema_version"] = 1
            file.attrs["coordinate_order"] = "y,x"

            transform = file.create_group("transform")
            transform["matrix"] = self.transform.matrix
            transform["offset"] = self.transform.offset
            file["source_points"] = self.source_points
            file["measured_points"] = self.measured_points
            file["output_shape"] = np.asarray(self.output_shape, dtype=int)

            if include_images and self.images is not None:
                file["images"] = self.images

    @classmethod
    def load(cls, path: str | PathLike[str]):
        """Load and validate a calibration from an HDF5 file."""
        with h5py.File(path, "r") as file:
            schema_version = file.attrs.get("schema_version")
            if schema_version != 1:
                if isinstance(schema_version, np.generic):
                    schema_version = schema_version.item()
                raise ValueError(
                    f"Unsupported calibration schema version {schema_version!r}."
                )

            coordinate_order = file.attrs.get("coordinate_order")
            if coordinate_order != "y,x":
                raise ValueError(
                    f"Unsupported coordinate order {coordinate_order!r}."
                )

            transform = SimilarityTransform(
                matrix=file["transform/matrix"][...],
                offset=file["transform/offset"][...],
            )
            source_points = file["source_points"][...]
            measured_points = file["measured_points"][...]
            output_shape = tuple(file["output_shape"][...])
            images = file["images"][...] if "images" in file else None

        return cls(
            transform=transform,
            source_points=source_points,
            measured_points=measured_points,
            output_shape=output_shape,
            images=images,
        )


def fit_centroid(image, threshold=0.5):
    """Return the thresholded intensity centroid in ``(y, x)`` order."""
    max_val = np.max(image)
    threshold_value = threshold * max_val

    # Create mask for pixels above threshold
    mask = image >= threshold_value

    # Calculate total weight (sum of intensities above threshold)
    total_weight = np.sum(image[mask])

    if total_weight <= 0:
        return np.array([np.nan, np.nan])

    # Get coordinates
    y_coords, x_coords = np.indices(image.shape)

    # Calculate weighted centroids
    x_centroid = np.sum(x_coords[mask] * image[mask]) / total_weight
    y_centroid = np.sum(y_coords[mask] * image[mask]) / total_weight

    return np.array([y_centroid, x_centroid])


def similarity_procrustes(X, Y):
    """
    Solve the similarity Procrustes problem with an orthogonal matrix R.

    Finds s >= 0, R in O(d), and t in R^d minimizing

        ||Y - (s X R.T + t)||_F^2

    where X and Y are arrays of shape (n_points, dimension).

    Reflections/parities are allowed, so det(R) may be +1 or -1.
    This model intentionally uses one uniform scale for every dimension. It
    does not represent anisotropic scaling or shear.

    Parameters
    ----------
    X : array_like, shape (n, d)
        Source points.
    Y : array_like, shape (n, d)
        Target points.

    Returns
    -------
    s : float
        Uniform scale.
    R : ndarray, shape (d, d)
        Orthogonal matrix.
    t : ndarray, shape (d,)
        Translation vector.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    if X.shape != Y.shape:
        raise ValueError(
            f"X and Y must have the same shape, got {X.shape} and {Y.shape}."
        )

    if X.ndim != 2:
        raise ValueError("X and Y must be 2D arrays of shape (n_points, dimension).")

    n, d = X.shape

    if n < 1:
        raise ValueError("Need at least one point.")

    # Centroids
    x_mean = X.mean(axis=0)
    y_mean = Y.mean(axis=0)

    # Centered data
    X0 = X - x_mean
    Y0 = Y - y_mean

    norm_X0_sq = np.sum(X0**2)

    if norm_X0_sq == 0:
        raise ValueError(
            "All source points are identical, so the scale/rotation is not identifiable."
        )

    rank = np.linalg.matrix_rank(X0)
    if rank < d:
        raise ValueError(
            f"Source points span only {rank} dimensions; "
            f"{d} are required to identify the transform."
        )

    # Cross-covariance-like matrix.
    # This corresponds to C = Y0.T @ X0 in row-vector convention.
    C = Y0.T @ X0

    if np.linalg.matrix_rank(C) < d:
        raise ValueError(
            "The measurements do not uniquely identify an orthogonal transform."
        )

    # SVD
    U, singular_values, Vt = np.linalg.svd(C)

    # Orthogonal Procrustes solution with reflections allowed
    R = U @ Vt

    # Uniform scale
    s = singular_values.sum() / norm_X0_sq

    # Translation
    t = y_mean - s * (R @ x_mean)

    return s, R, t


def calibrate(
    base_mode,
    mode2holo,
    measure,
    images,
    Xs,
    slm,
    settle_time=0.3,
    mode="direct",
):
    """Acquire images for known mode shifts and fit a similarity transform.

    For each shift in ``Xs``, a hologram is prepared from ``base_mode`` and
    displayed through ``slmcontrol.prepare_and_measure``. The corresponding
    image centroid is then fitted. Finally, a similarity transform mapping
    absolute coordinates in the shifted mode array to the measured centroids
    is calculated.

    Parameters
    ----------
    base_mode : array_like, shape (height, width)
        Two-dimensional optical mode from which shifted calibration modes are
        generated.
    mode2holo : callable
        Function called as ``mode2holo(mode)`` to convert a shifted optical
        mode into the array displayed by the SLM.
    measure : callable
        Acquisition callback called as ``measure(n)`` by
        ``slmcontrol.prepare_and_measure`` after hologram ``n`` is displayed
        and the settling delay has elapsed. The callback must acquire one image
        and write it into ``images[n]``. It must not change the order of the
        measurements.
    images : ndarray, shape (n_shifts, image_height, image_width)
        Preallocated output array populated by ``measure``. Its first dimension
        must equal ``len(Xs)``. Every element ``images[n]`` must contain the
        image acquired for ``Xs[n]`` when acquisition completes.
    Xs : array_like of integer, shape (n_shifts, 2)
        Pixel shifts in ``(dy, dx)`` order. In both modes, these shifts are
        added to the center of the relevant mode array when fitting so that
        the source points and fitted transform use absolute array coordinates.
    slm : object
        SLM object accepted by ``slmcontrol.prepare_and_measure``.
    settle_time : float, default 0.3
        Delay, in seconds, between displaying a hologram and calling
        ``measure``.
    mode : {"direct", "fourier"}, default "direct"
        Domain in which to shift ``base_mode``. ``"direct"`` rolls the mode
        itself. ``"fourier"`` rolls its two-dimensional Fourier transform and
        converts the inverse transform into a hologram.

    Returns
    -------
    CalibrationResult
        The fitted similarity transform, absolute source points, measured
        centroids, and raw acquisition images.

    Notes
    -----
    ``measure`` and ``images`` form a shared mutation contract: this function
    does not collect or reorder callback return values. After acquisition, it
    reads every frame directly from ``images`` in index order.

    The fitted calibration is intentionally restricted to a similarity
    transform: one uniform scale, an orthogonal rotation or reflection, and a
    translation. It cannot represent independent scaling along each axis or
    shear. This constraint is part of the calibration model rather than an
    approximation to a general affine fit.
    """
    Xs = np.asarray(Xs)
    if Xs.ndim != 2 or Xs.shape[1] != 2:
        raise ValueError("Xs must have shape (n_shifts, 2) with (dy, dx) shifts.")
    if not np.issubdtype(Xs.dtype, np.integer):
        raise ValueError("Xs must contain integer pixel shifts.")

    mode_center = np.array(base_mode.shape) // 2

    if mode == "direct":
        source_points = Xs + mode_center

        def prepare(n):
            return mode2holo(np.roll(base_mode, shift=Xs[n], axis=(0, 1)))
    elif mode == "fourier":
        source_points = Xs + mode_center

        def prepare(n):
            ft_mode = np.fft.fft2(base_mode)
            shifted_ft_mode = np.roll(ft_mode, shift=Xs[n], axis=(0, 1))
            return mode2holo(np.fft.ifft2(shifted_ft_mode))
    else:
        raise ValueError(f"Invalid mode {mode}")

    slmcontrol.prepare_and_measure(prepare, measure, slm, settle_time, len(Xs))

    Ys = np.array([fit_centroid(image) for image in images])
    invalid = np.flatnonzero(~np.all(np.isfinite(Ys), axis=1))
    if invalid.size:
        raise ValueError(
            "Could not determine finite centroids for measurements "
            f"{invalid.tolist()}."
        )

    try:
        s, R, t = similarity_procrustes(source_points, Ys)
        return CalibrationResult(
            transform=SimilarityTransform(matrix=s * R, offset=t),
            source_points=source_points,
            measured_points=Ys,
            output_shape=np.array([*base_mode.shape]),
            images=images,
        )
    except ValueError as e:
        print(f"Calibration resulted in an error: {e}")
        return CalibrationResult(
            transform=SimilarityTransform(matrix=np.full((2, 2), np.nan), offset=np.full(2, np.nan)),
            source_points=source_points,
            measured_points=Ys,
            output_shape=np.array([*base_mode.shape]),
            images=images,
        )
