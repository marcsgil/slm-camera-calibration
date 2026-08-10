import h5py
import numpy as np
import pytest
from scipy.ndimage import affine_transform

import slm_camera_calibration.calibration as calibration
from slm_camera_calibration import (
    CalibrationResult,
    SimilarityTransform,
    calibrate,
    fit_centroid,
    identity_transform,
    similarity_procrustes,
)


def test_fit_centroid_returns_y_x_coordinates():
    image = np.zeros((7, 8))
    image[2, 5] = 4
    image[4, 5] = 2

    centroid = fit_centroid(image)

    assert centroid == pytest.approx([8 / 3, 5])


def test_identity_transform_returns_input_unchanged():
    mode = np.ones((3, 4), dtype=complex)

    assert identity_transform(mode) is mode


def test_similarity_procrustes_recovers_reflected_transform():
    source = np.array([[-2, -1], [-1, 2], [1, -2], [3, 1]], dtype=float)
    scale = 2.5
    rotation = np.array([[0, 1], [1, 0]], dtype=float)
    offset = np.array([7, -4], dtype=float)
    target = (scale * rotation @ source.T).T + offset

    fitted_scale, fitted_rotation, fitted_offset = similarity_procrustes(
        source, target
    )

    assert fitted_scale == pytest.approx(scale)
    assert fitted_rotation == pytest.approx(rotation)
    assert fitted_offset == pytest.approx(offset)


def test_similarity_procrustes_rejects_rank_deficient_source_points():
    source = np.array([[0, 0], [1, 1], [2, 2]], dtype=float)

    with pytest.raises(ValueError, match="Source points span only 1 dimensions"):
        similarity_procrustes(source, source)


def test_similarity_procrustes_rejects_rank_deficient_measurements():
    source = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    target = np.zeros_like(source)

    with pytest.raises(
        ValueError, match="measurements do not uniquely identify"
    ):
        similarity_procrustes(source, target)


def test_similarity_transform_inverse():
    transform = SimilarityTransform(
        matrix=2 * np.array([[0, -1], [1, 0]], dtype=float),
        offset=np.array([10, 20], dtype=float),
    )
    points = np.array([[-2, 3], [0, 0], [4, 1]], dtype=float)
    transformed = (transform.matrix @ points.T).T + transform.offset
    inverse = transform.inverse()

    recovered = (inverse.matrix @ transformed.T).T + inverse.offset

    assert recovered == pytest.approx(points)


@pytest.mark.parametrize("include_images", [True, False])
def test_calibration_result_hdf5_round_trip(tmp_path, include_images):
    result = CalibrationResult(
        transform=SimilarityTransform(
            matrix=np.array([[2, 0], [0, -2]], dtype=float),
            offset=np.array([5, 6], dtype=float),
        ),
        source_points=np.array([[0, 0], [1, 0], [0, 1]]),
        measured_points=np.array([[5, 6], [7, 6], [5, 4]], dtype=float),
        output_shape=(3, 3),
        images=np.arange(27).reshape(3, 3, 3),
    )
    path = tmp_path / "calibration.h5"

    result.save(path, include_images=include_images)
    loaded = CalibrationResult.load(path)

    assert loaded.transform.matrix == pytest.approx(result.transform.matrix)
    assert loaded.transform.offset == pytest.approx(result.transform.offset)
    assert np.array_equal(loaded.source_points, result.source_points)
    assert loaded.measured_points == pytest.approx(result.measured_points)
    assert loaded.output_shape == result.output_shape
    if include_images:
        assert np.array_equal(loaded.images, result.images)
    else:
        assert loaded.images is None


def test_calibration_result_rejects_unknown_schema(tmp_path):
    path = tmp_path / "calibration.h5"
    with h5py.File(path, "w") as file:
        file.attrs["schema_version"] = 999
        file.attrs["coordinate_order"] = "y,x"

    with pytest.raises(ValueError, match="schema version 999"):
        CalibrationResult.load(path)


def test_calibrate_acquires_images_and_returns_transform(monkeypatch):
    shifts = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    images = np.empty((len(shifts), 9, 9))
    base_mode = np.arange(25).reshape(5, 5)
    mode_center = np.array(base_mode.shape) // 2
    prepared = []
    slm = object()

    def prepare_and_measure(prepare, measure, received_slm, settle_time, count):
        assert received_slm is slm
        assert settle_time == 0.125
        assert count == len(shifts)
        for n in range(count):
            prepared.append(prepare(n))
            measure(n)

    def measure(n):
        images[n].fill(0)
        y, x = shifts[n] + 4
        images[n, y, x] = 1

    monkeypatch.setattr(
        calibration.slmcontrol,
        "prepare_and_measure",
        prepare_and_measure,
    )

    result = calibrate(
        base_mode=base_mode,
        mode2holo=lambda mode: mode,
        measure=measure,
        images=images,
        Xs=shifts,
        slm=slm,
        settle_time=0.125,
    )

    assert len(prepared) == len(shifts)
    for shifted_mode, shift in zip(prepared, shifts):
        assert np.array_equal(
            shifted_mode,
            np.roll(base_mode, shift=shift, axis=(0, 1)),
        )
    assert result.transform.matrix == pytest.approx(np.eye(2))
    assert result.transform.offset == pytest.approx([2, 2])
    assert np.array_equal(result.source_points, shifts + mode_center)
    assert result.measured_points == pytest.approx(shifts + 4)
    assert result.images is images

    camera_image = np.zeros((9, 9))
    camera_image[2:7, 2:7] = base_mode
    corrected = affine_transform(
        camera_image,
        matrix=result.transform.matrix,
        offset=result.transform.offset,
        output_shape=base_mode.shape,
        order=0,
    )
    assert np.array_equal(corrected, base_mode)


def test_calibration_accepts_centered_inverse_fft(monkeypatch):
    shifts = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    base_mode = np.arange(25).reshape(5, 5)
    fft_center = np.array(base_mode.shape) // 2
    fft_points = shifts + fft_center
    camera_offset = np.array([2, 1])
    images = np.empty((len(shifts), 8, 8))
    prepared = []

    def prepare_and_measure(prepare, measure, slm, settle_time, count):
        for n in range(count):
            prepared.append(prepare(n))
            measure(n)

    def measure(n):
        images[n].fill(0)
        y, x = fft_points[n] + camera_offset
        images[n, y, x] = 1

    monkeypatch.setattr(
        calibration.slmcontrol,
        "prepare_and_measure",
        prepare_and_measure,
    )

    result = calibrate(
        base_mode=base_mode,
        inverse_transform=lambda mode: np.fft.fftshift(
            np.fft.ifft2(np.fft.ifftshift(mode))
        ),
        mode2holo=lambda mode: mode,
        measure=measure,
        images=images,
        Xs=shifts,
        slm=object(),
    )

    for shifted_mode, shift in zip(prepared, shifts):
        expected = np.fft.fftshift(
            np.fft.ifft2(
                np.fft.ifftshift(
                    np.roll(base_mode, shift=shift, axis=(0, 1))
                )
            )
        )
        assert shifted_mode == pytest.approx(expected)
    assert np.array_equal(result.source_points, fft_points)
    assert result.transform.matrix == pytest.approx(np.eye(2))
    assert result.transform.offset == pytest.approx(camera_offset)
    assert result.measured_points == pytest.approx(fft_points + camera_offset)


@pytest.mark.parametrize(
    ("shifts", "message"),
    [
        (np.array([0, 1]), r"shape \(n_shifts, 2\)"),
        (np.array([[0.5, 1.0]]), "integer pixel shifts"),
    ],
)
def test_calibrate_validates_shifts_before_acquisition(
    monkeypatch, shifts, message
):
    def unexpected_acquisition(*args):
        pytest.fail("acquisition should not start")

    monkeypatch.setattr(
        calibration.slmcontrol,
        "prepare_and_measure",
        unexpected_acquisition,
    )

    with pytest.raises(ValueError, match=message):
        calibrate(
            base_mode=np.ones((3, 3)),
            inverse_transform=lambda mode: mode,
            mode2holo=lambda mode: mode,
            measure=lambda n: None,
            images=np.empty((len(shifts), 3, 3)),
            Xs=shifts,
            slm=object(),
        )


def test_calibrate_reports_invalid_centroid_indices(monkeypatch):
    shifts = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    images = np.zeros((len(shifts), 5, 5))

    def prepare_and_measure(prepare, measure, slm, settle_time, count):
        for n in range(count):
            prepare(n)
            measure(n)

    monkeypatch.setattr(
        calibration.slmcontrol,
        "prepare_and_measure",
        prepare_and_measure,
    )

    with pytest.raises(
        ValueError,
        match=r"finite centroids for measurements \[0, 1, 2, 3\]",
    ):
        calibrate(
            base_mode=np.ones((3, 3)),
            inverse_transform=lambda mode: mode,
            mode2holo=lambda mode: mode,
            measure=lambda n: None,
            images=images,
            Xs=shifts,
            slm=object(),
        )


@pytest.mark.parametrize(
    ("kwargs", "exception", "message"),
    [
        (
            {"base_mode": np.ones(3)},
            ValueError,
            "base_mode must be a two-dimensional array",
        ),
        (
            {"inverse_transform": 1},
            TypeError,
            "inverse_transform must be callable",
        ),
        (
            {"images": np.empty((3, 5, 5))},
            ValueError,
            "first dimension equal to len\\(Xs\\)",
        ),
    ],
)
def test_calibrate_validates_plane_inputs_before_acquisition(
    monkeypatch, kwargs, exception, message
):
    def unexpected_acquisition(*args):
        pytest.fail("acquisition should not start")

    monkeypatch.setattr(
        calibration.slmcontrol,
        "prepare_and_measure",
        unexpected_acquisition,
    )
    arguments = {
        "base_mode": np.ones((3, 3)),
        "inverse_transform": lambda mode: mode,
        "mode2holo": lambda mode: mode,
        "measure": lambda n: None,
        "images": np.empty((4, 5, 5)),
        "Xs": np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]),
        "slm": object(),
    }
    arguments.update(kwargs)

    with pytest.raises(exception, match=message):
        calibrate(**arguments)


def test_calibrate_rejects_non_2d_inverse_transform_output(monkeypatch):
    shifts = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])

    def prepare_and_measure(prepare, measure, slm, settle_time, count):
        prepare(0)

    monkeypatch.setattr(
        calibration.slmcontrol,
        "prepare_and_measure",
        prepare_and_measure,
    )

    with pytest.raises(ValueError, match="must return a two-dimensional"):
        calibrate(
            base_mode=np.ones((3, 3)),
            inverse_transform=lambda mode: mode.ravel(),
            mode2holo=lambda mode: mode,
            measure=lambda n: None,
            images=np.empty((len(shifts), 5, 5)),
            Xs=shifts,
            slm=object(),
        )
