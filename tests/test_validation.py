import numpy as np
import pytest

from ego_pipeline.validation import validate_calibration


def test_stereo_and_imu_require_actual_sync_and_units():
    camera = {
        "width": 320,
        "height": 240,
        "fx": 300,
        "fy": 300,
        "cx": 160,
        "cy": 120,
        "distortion_model": "pinhole",
        "distortion": [],
    }
    index = {
        "width": 320,
        "height": 240,
        "timestamps_s": [0, 0.033],
        "right": {"width": 320, "height": 240, "timestamps_s": [0, 0.033]},
    }
    transform = np.eye(4)
    transform[0, 3] = 0.1
    data = {
        "camera": camera,
        "right_camera": camera,
        "stereo": {"baseline_m": 0.1, "T_left_right": transform.tolist(), "synchronized": True},
    }
    validate_calibration(data, index, stereo=True)
    with pytest.raises(ValueError, match="T_camera_imu"):
        validate_calibration(data, index, stereo=True, inertial=True)
    data["stereo"]["baseline_m"] = 0.2
    with pytest.raises(ValueError, match="baseline_m"):
        validate_calibration(data, index, stereo=True)
    data["stereo"]["baseline_m"] = 0.1
    index["right"]["timestamps_s"] = [0, 0.04]
    with pytest.raises(ValueError, match="同步"):
        validate_calibration(data, index, stereo=True)


def test_provided_intrinsics_must_match_original_size():
    with pytest.raises(ValueError, match="分辨率"):
        validate_calibration(
            {
                "camera": {
                    "width": 640,
                    "height": 480,
                    "fx": 300,
                    "fy": 300,
                    "cx": 160,
                    "cy": 120,
                    "distortion_model": "pinhole",
                    "distortion": [],
                }
            },
            {"width": 320, "height": 240},
        )
