import json
import sys

import numpy as np
import pytest
import uproot

from wh_mass_grid import expected_limits, main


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


def test_shared_color_range_preserves_medians(tmp_path, monkeypatch):
    fit = tmp_path / "fit.root"
    with uproot.recreate(fit) as f:
        f["limit"] = {"quantileExpected": np.array([.025, .16, .5, .84, .975]),
                      "limit": np.array([.2, .4, .6, .8, 1.])}
    spec = tmp_path / "grid.json"
    spec.write_text(json.dumps(dict(template_pb=2., wh_pb=2., w_leptonic_br=.25,
                                    rmax=100, points=[dict(a0=30, a1=12, fit=fit.name)])))
    out = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", ["grid", str(spec), str(out), "--rate-range", ".95", "1.9"])
    main()
    row, = json.loads((out / "limits.json").read_text())
    assert row["rate_pb"][2] == 1.2 and row["branching_limit"][2] == 2.4
    assert all((out / n).stat().st_size for n in ("rate.png", "branching_fraction.png"))
    monkeypatch.setattr(sys, "argv", ["grid", str(spec), str(out), "--rate-range", "2", "1"])
    with pytest.raises(SystemExit):
        main()
