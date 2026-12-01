import numpy as np
import pytest

from task_driven_sr.training.data import _fit
from task_driven_sr.training.lrlpr_registration import HR_SIZE, LR_SIZE, corner_fit, registered_hr


def test_identity_registration_reproduces_the_letterbox_canvas():
    rng = np.random.default_rng(0)
    image = (rng.random((33, 88, 3)) * 255).astype(np.uint8)
    warped, mask = registered_hr(image, (1.0, 1.0, 0.0, 0.0))
    assert np.array_equal(mask, _fit(np.ones(image.shape[:2], np.float32), HR_SIZE, mask=True))
    smooth = _fit(np.full_like(image, 90), HR_SIZE)
    flat, _ = registered_hr(np.full_like(image, 90), (1.0, 1.0, 0.0, 0.0))
    assert np.array_equal(flat[mask > 0], smooth[mask > 0])
    # Bicubic resampling of the same geometry: interior pixels agree up to interpolation detail.
    interior = np.zeros_like(mask, bool); interior[8:-8, 8:-8] = mask[8:-8, 8:-8] > 0
    assert np.abs(warped.astype(float) - _fit(image, HR_SIZE).astype(float))[interior].mean() < 25


def test_corner_fit_recovers_scale_and_shift():
    hr_hw, lr_hw = (33, 88), (20, 48)
    hr = np.array([[2, 3], [85, 2], [85, 30], [3, 30]], float)
    # Corners of the same plate drawn on the LR crop at 0.9 relative scale and a small offset.
    sample = {"corners": (np.array([[3, 2], [44, 2], [44, 17], [3, 17]], float), hr),
              "lr_hw": np.array(lr_hw), "hr_hw": np.array(hr_hw)}
    sx, sy, tx, ty = corner_fit(sample)
    assert 0.8 < sx < 1.0 and 0.8 < sy < 1.2 and abs(tx) < 3 and abs(ty) < 3
    assert corner_fit({**sample, "corners": None}) is None


def test_loader_rejects_partial_registration(tmp_path):
    from task_driven_sr.training.study_data import LRLPRMixture

    split = tmp_path / "split.csv"
    split.write_text("scene_relpath,scenario,layout,plate_text,split,prior_diagnostic\n"
                     "train/Scenario-A/Brazilian/track_1,A,Brazilian,ABC1234,val,False\n")
    registration = tmp_path / "registration.csv"
    registration.write_text("scene_relpath,scenario,split,method,sx,sy,tx,ty,ncc_identity,ncc_registered,coverage,"
                            "corner_err_identity,corner_err_corner_fit,corner_err_registered,status\n")
    paths = {"lrlpr_split": str(split), "lrlpr": str(tmp_path), "lrlpr_registration": str(registration)}
    with pytest.raises(ValueError, match="lack an HR registration"):
        LRLPRMixture(paths, {"lrlpr_a": 1}, "val", False, LR_SIZE, HR_SIZE)
