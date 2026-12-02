import json

import numpy as np
import pytest

pytest.importorskip("scipy", reason="Optional exact Poisson intervals for the signed stack renderer")
from signed_stack_panels import Stack, draw, main, plt, poisson_errors


def payload():
    parts = {k: [1., 2., 0.] for k in ("TTTo2L2Nu", "TTToSemiLeptonic", "TTToHadronic",
             "ST", "WJets", "DYJets", "QCD", "VV", "WHplus", "WHminus")}
    parts["DYJets"][0] = -2.
    return dict(edges=[0., 1., 2., 4.], processes=parts, data=[9, 21, 0],
                prediction=sum(map(np.array, parts.values())).tolist(),
                covariance=[[4,1,0], [1,9,0], [0,0,0]], signal_by_mass={"example":[0,2,0]},
                signal_display_multiplier=200)


def test_fold_covariance_and_keep_signed_yields():
    s = Stack.load(payload(), "example")
    assert s.parts["DYJets"][0] == -2
    assert s.parts["WH"].tolist() == [2,4,0]
    assert s.parts["TT"].tolist() == [3,6,0]
    q = s.rebin([0,2,4])
    np.testing.assert_array_equal(q.cov, [[15,0],[0,0]])
    np.testing.assert_allclose(q.pred, sum(q.parts.values()))
    assert q.signal.tolist() == [2,0] and q.scale == 200
    for edges in ([0,1.5,4], [1,2,4], [0,1,5], [0,2,2,4]):
        with pytest.raises(ValueError):
            s.rebin(edges)


@pytest.mark.parametrize("bad", ["fractional", "masked", "covariance", "missing_wh", "extra_tt", "total"])
def test_fails_closed(bad):
    d = payload()
    if bad=="fractional":
        d["data"][0]=1.5
    elif bad=="masked":
        d["data"][-1]=None
    elif bad=="covariance":
        d["covariance"][0][1]=d["covariance"][1][0]=99
    elif bad=="missing_wh":
        del d["processes"]["WHminus"]
    elif bad=="extra_tt":
        d["processes"]["TT"]=[1,1,0]
    else:
        d["prediction"][1]+=1
    with pytest.raises((ValueError,AssertionError)):
        Stack.load(d, "example")


@pytest.mark.parametrize("mode", ["linear", "signed-log"])
def test_no_clipped_signal_negative_or_invalid_ratio(mode):
    d = Stack.load(payload(), "example")
    fig, (ax, rr) = plt.subplots(2,1)
    draw(ax,rr,d,{"title":"Test","xlabel":"Observable"},mode)
    assert ax.get_ylim()[0] < -2 and ax.get_ylim()[1] > 400
    data_line = rr.containers[-1].lines[0]
    assert len(data_line.get_ydata()) == 2
    np.testing.assert_allclose(data_line.get_ydata(),d.data[:2]/d.pred[:2])
    plt.close(fig)
    errs = poisson_errors(np.array([0.,1.]))
    assert errs[0,0] == 0 and errs[1,0] == pytest.approx(1.84102,abs=1e-5)


def test_cli_fixture(tmp_path, monkeypatch):
    from PIL import Image
    p = tmp_path/"input.json"
    p.write_text(json.dumps(payload()))
    config = tmp_path/"config.json"
    spec = {"file":p.name, "title":"Example", "xlabel":"Score"}
    config.write_text(json.dumps(dict(panels=[spec,spec],lumi_pb=1000,mass="example",signal_label="Signal")))
    out = tmp_path/"pair.png"
    monkeypatch.setattr("sys.argv", ["signed_stack_panels",str(config),str(out)])
    main()
    with Image.open(out) as im:
        assert im.width == im.height * 2
    p.write_text(json.dumps(dict(payload(),luminosity_pb=2000)))
    with pytest.raises(ValueError,match="Exposure"):
        main()
