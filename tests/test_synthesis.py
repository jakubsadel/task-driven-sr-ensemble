from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from task_driven_sr.synthesis import load_profiles, synthesize_burst

PROFILES = Path(__file__).resolve().parents[1] / "configs/synthesis/lrlpr-v5.yaml"


def _plate(seed=0):
    rng = np.random.default_rng(seed)
    hr = np.full((40, 96, 3), 230, np.uint8)
    hr[12:28, 8:88:8] = rng.integers(0, 60, (16, 10, 3), dtype=np.uint8)
    return hr


@pytest.mark.parametrize("scenario", ["A", "B"])
def test_shipped_profiles_give_reproducible_native_size_bursts(scenario):
    profile = load_profiles(PROFILES)[scenario]
    first = synthesize_burst(_plate(), (45, 19), profile, seed=7)
    again = synthesize_burst(_plate(), (45, 19), profile, seed=7)
    other = synthesize_burst(_plate(), (45, 19), profile, seed=8)
    assert len(first) == 9
    assert all(f.shape == (19, 45, 3) and f.dtype == np.uint8 for f in first)
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    assert not all(np.array_equal(a, b) for a, b in zip(first, other))


@pytest.mark.parametrize(("field", "invalid"), [
    ("jpeg_quality", (45, 30)),
    ("gain", (0.8, float("inf"))),
    ("scale_jitter", (0, 1)),
    ("sharpen_sigma", float("nan")),
    ("resave_quality", 90.5),
])
def test_invalid_profile_fails_before_rendering(field, invalid):
    with pytest.raises(ValueError, match=field):
        replace(load_profiles(PROFILES)["B"], **{field: invalid})
