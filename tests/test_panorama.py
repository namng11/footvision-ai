import numpy as np

from src.pitch_mapper import PanoramaCandidate, PitchMapper


def camera():
    k = np.array([[500., 0, 640], [0, 500, 360], [0, 0, 1]])
    new = np.array([[400., 0, 600], [0, 400, 320], [0, 0, 1]])
    h = np.array([[5., 0, 400], [0, 5, 220], [0, 0, 1]])
    return PanoramaCandidate(k, np.array([-0.06, 0.02, 0., 0.]), new, h)


def test_inverse_uses_rectified_pixels_and_corner_origin():
    model = camera()
    np.testing.assert_allclose(model.to_pitch([[640, 360]]), [[40, 20]], atol=1e-6)
    pitch = np.array([[0, 0], [105, 68], [52.5, 34], [16.5, 42]])
    np.testing.assert_allclose(model.to_pitch(model.to_pixels(pitch)), pitch, atol=1e-6)


def test_failed_independent_check_keeps_feet_unmapped():
    model = camera()
    points = np.array([[10., 12], [10, 55], [90, 12], [90, 55]])
    rectified = model.rectify(model.to_pixels(points))
    points[0, 0] += 3
    mapper = PitchMapper.from_homography(np.linalg.inv(model.pitch_to_rectified), rectified, points)
    assert not mapper.calibration_valid
    assert mapper.coordinate_mode == "image_space"
    assert mapper.map_foot(640, 360, 1280, 720)[:2] == (None, None)
