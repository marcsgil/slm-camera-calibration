# SLM camera calibration

`slm-camera-calibration` measures the correspondence between coordinates on a
computational optical plane and camera coordinates. It fits a similarity
transform with a uniform scale, an orthogonal rotation or reflection, and a
translation. Coordinates and shifts consistently use NumPy axis order:
`(y, x)`.

The package deliberately does not fit anisotropic scaling or shear.

## Installation

The package requires Python 3.12 or newer. Install the latest version directly
from GitHub with [uv](https://docs.astral.sh/uv/):

```shell
uv add "slm-camera-calibration @ git+https://github.com/marcsgil/slm-camera-calibration.git"
```

Alternatively, install it into the active Python environment with pip:

```shell
python -m pip install "slm-camera-calibration @ git+https://github.com/marcsgil/slm-camera-calibration.git"
```

To work on the package itself, clone the repository and install its runtime and
test dependencies:

```shell
git clone https://github.com/marcsgil/slm-camera-calibration.git
cd slm-camera-calibration
uv sync --group dev
```

## Calibration

`calibrate` needs an optical field on the plane being calibrated, an inverse
field transform from that plane to the SLM plane, a mode-to-hologram converter,
an SLM, and an acquisition callback:

```python
import numpy as np

from slm_camera_calibration import calibrate

shifts = np.array([
    [-20, -20],
    [-20,  20],
    [ 20, -20],
    [ 20,  20],
])

images = np.empty((len(shifts), camera_height, camera_width), dtype=np.uint16)

def measure(n):
    images[n] = camera.capture()

result = calibrate(
    base_mode=base_mode,
    inverse_transform=inverse_transform,
    mode2holo=mode2holo,
    measure=measure,
    images=images,
    Xs=shifts,
    slm=slm,
    settle_time=0.3,
)
```

`Xs` must be an integer array of `(dy, dx)` shifts with shape
`(n_measurements, 2)`. Each shift is applied directly to `base_mode` on its
computational plane. The shifted field is then mapped to the SLM plane with
`inverse_transform` and passed to `mode2holo`:

```python
shifted_mode = np.roll(base_mode, shift=Xs[n], axis=(0, 1))
slm_mode = inverse_transform(shifted_mode)
hologram = mode2holo(slm_mode)
```

`np.roll` is periodic. Pad the computational grid or restrict the shifts when
content must not wrap across an array boundary.

The fitted source point is an absolute computational-plane array coordinate
rather than a shift relative to the center:

```python
source_point = Xs[n] + np.array(base_mode.shape) // 2
```

Thus `(0, 0)` is the top-left array element, consistently with NumPy and SciPy
image coordinates. When `base_mode` represents a Fourier plane, it should use
an `fftshift`-centered convention so that zero frequency is at
`np.array(base_mode.shape) // 2`.

For calibration directly on the SLM plane, use the identity transform:

```python
result = calibrate(
    base_mode=slm_mode,
    mode2holo=mode2holo,
    measure=measure,
    images=images,
    Xs=shifts,
    slm=slm,
)
```

Omitting `inverse_transform` uses the package's `identity_transform` helper.

For centered Fourier-plane calibration, both arrays can use centered
coordinates:

```python
def transform(slm_mode):
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(slm_mode))
    )

def inverse_transform(fourier_mode):
    return np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(fourier_mode))
    )

base_mode = transform(slm_base_mode)
```

Other optical models can supply any inverse field operator with the same
contract. The calibration code does not interpret or save the operator.

The acquisition callback is called as `measure(n)` after hologram `n` has been
displayed. It must write the corresponding camera frame into `images[n]`.
The order must match `Xs`: the centroid extracted from `images[n]` is paired
with `Xs[n]`.

Calibration fails when a finite centroid cannot be extracted or when the
points do not contain enough independent information to identify the
transform.

## Applying the transform

The fitted relationship maps an absolute pixel coordinate `X` in the mode
array to a camera coordinate `Y`:

```python
Y = result.transform.matrix @ X + result.transform.offset
```

`X` is a coordinate in the computational-plane `base_mode` array.

`scipy.ndimage.affine_transform` uses a pull transform, mapping output
coordinates to input coordinates. Therefore, to resample a camera image onto
an SLM-coordinate output grid, pass the fitted transform directly:

```python
from scipy.ndimage import affine_transform

computational_coordinates = affine_transform(
    camera_image,
    matrix=result.transform.matrix,
    offset=result.transform.offset,
    output_shape=result.output_shape,
)
```

The output grid must have the same shape and pixel coordinate system as
`base_mode`. Calibrating and resampling grids of the same shape requires no
manual center-offset correction.

For the reverse resampling direction, use the inverse:

```python
inverse = result.transform.inverse()

camera_coordinates = affine_transform(
    computational_plane_image,
    matrix=inverse.matrix,
    offset=inverse.offset,
    output_shape=camera_shape,
)
```

## Saving and loading

A calibration result can be saved as a versioned HDF5 file:

```python
result.save("calibration.h5")
```

The file contains the fitted matrix and offset, source shifts, measured
centroids, coordinate convention, schema version, and raw images. To omit the
potentially large raw image dataset:

```python
result.save("calibration.h5", include_images=False)
```

Loading restores the complete result:

```python
from slm_camera_calibration import CalibrationResult

result = CalibrationResult.load("calibration.h5")
```

Saving replaces an existing destination file. The supplied
`inverse_transform` is executable user code and is deliberately not stored in
the HDF5 file. The caller is responsible for preserving it and for using the
same computational-plane coordinate convention when reusing a calibration.

## Development

Run the test suite with:

```shell
uv run pytest
```
