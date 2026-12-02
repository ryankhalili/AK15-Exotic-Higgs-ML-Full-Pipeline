import numpy as np
import pytest
import uproot

from wh_mass_grid import expected_limits


def test_conversion(tmp_path):
    path = tmp_path / "fit.root"
    with uproot.recreate(path) as f:
        f["limit"] = {"quantileExpected": np.array([.025, .16, .50, .84, .975]),
                      "limit": np.array([.4, .6, 1., 1.5, 2.])}
    rate, br = expected_limits(path, 2., 1.373, .2172, 100.)
    assert rate[2] == 2.
    np.testing.assert_allclose(rate / .2982156, br)
    with pytest.raises(ValueError):
        expected_limits(path, 1., 1.373, 0., 100.)
    with uproot.recreate(path) as f:
        f["limit"] = {"quantileExpected": np.array([-1.]), "limit": np.array([1.])}
    with pytest.raises(ValueError):
        expected_limits(path, 1., 1.373, .2172, 100.)
