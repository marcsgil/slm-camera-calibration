# SLM camera calibration

`slm-camera-calibration` measures the correspondence between spatial light
modulator (SLM) shifts and camera coordinates. It fits a similarity transform
with a uniform scale, an orthogonal rotation or reflection, and a translation.
Coordinates and shifts consistently use NumPy axis order: `(y, x)`.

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

`calibrate` needs an optical mode, a mode-to-hologram converter, an SLM, and an
acquisition callback:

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
    mode2holo=mode2holo,
    measure=measure,
    images=images,
    Xs=shifts,
    slm=slm,
    settle_time=0.3,
    mode="direct",
)
```

`Xs` must be an integer array of `(dy, dx)` shifts with shape
`(n_measurements, 2)`. In direct mode, each shift is applied to `base_mode`. In
Fourier mode, each shift is applied to the two-dimensional Fourier transform
of `base_mode`.

In both modes, the fitted source point is an absolute array coordinate rather
than a shift relative to the center:

```python
source_point = Xs[n] + np.array(base_mode.shape) // 2
```

For direct mode, this is a coordinate in `base_mode`. For Fourier mode, it is a
coordinate in the `fftshift`-centered FFT array. Thus `(0, 0)` is the top-left
array element, consistently with NumPy and SciPy image coordinates.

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

In direct mode, `X` is a coordinate in the `base_mode` array. In Fourier mode,
it is a coordinate in the `fftshift`-centered FFT array.

`scipy.ndimage.affine_transform` uses a pull transform, mapping output
coordinates to input coordinates. Therefore, to resample a camera image onto
an SLM-coordinate output grid, pass the fitted transform directly:

```python
from scipy.ndimage import affine_transform

slm_coordinates = affine_transform(
    camera_image,
    matrix=result.transform.matrix,
    offset=result.transform.offset,
    output_shape=slm_shape,
)
```

The output grid must have the same shape and pixel coordinate system as the
array used for calibration. Calibrating and resampling modes of the same shape
requires no manual center-offset correction.

For the reverse resampling direction, use the inverse:

```python
inverse = result.transform.inverse()

camera_coordinates = affine_transform(
    slm_image,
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

Saving replaces an existing destination file.

## Development

Run the test suite with:

```shell
uv run pytest
```
