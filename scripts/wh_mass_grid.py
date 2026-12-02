"""Median expected WH limits from background-only Combine fits."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uproot

from limit_checks import validate_quantiles


def expected_limits(fit, template_pb, wh_pb, w_leptonic_br, rmax):
    if not (0 < w_leptonic_br <= 1 and np.isfinite([template_pb, wh_pb, rmax]).all()
            and min(template_pb, wh_pb, rmax) > 0):
        raise ValueError("Invalid cross section, branching fraction or fit range")
    with uproot.open(fit) as root:
        arrays = root["limit"].arrays(["quantileExpected", "limit"], library="np")
    rows = validate_quantiles([dict(quantileExpected=q, limit=r) for q, r in
                               zip(arrays["quantileExpected"], arrays["limit"])], rmax)
    rate_pb = np.array([row["limit"] for row in rows]) * template_pb
    branching_limit = rate_pb / (wh_pb * w_leptonic_br)
    return rate_pb, branching_limit


def render(points, field, label, out, limits=None, model="", sample=""):
    xs, ys = [sorted({p[key] for p in points}) for key in ("a0", "a1")]
    grid = np.full((len(ys), len(xs)), np.nan)
    for p in points:
        grid[ys.index(p["a1"]), xs.index(p["a0"])] = p[field][2]
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#ececec")
    fig, ax = plt.subplots(figsize=(5.1, 4.5), layout="constrained")
    lo, hi = limits or (None, None)
    im = ax.imshow(grid, origin="lower", cmap=cmap, aspect="auto", interpolation="nearest",
                   vmin=lo, vmax=hi)
    for j, i in zip(*np.where(np.isfinite(grid))):
        value = grid[j, i]
        ax.text(i, j, f"{value:.2f}", ha="center", va="center", fontsize=11,
                color="black" if im.norm(value) > .55 else "white")
    ax.set(xticks=range(len(xs)), xticklabels=xs, yticks=range(len(ys)), yticklabels=ys,
           xlabel=r"$m_{a_0}$ [GeV]", ylabel=r"$m_{a_1}$ [GeV]")
    ax.set_title(model, loc="left", fontsize=13, pad=9)
    ax.set_title(sample, loc="right", fontsize=10, pad=9)
    fig.colorbar(im, ax=ax, pad=.025, label=label)
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model-label", default="")
    p.add_argument("--sample-label", default="")
    p.add_argument("--rate-range", type=float, nargs=2, metavar=("LOW_PB", "HIGH_PB"),
                   help="Use the same color scale for independent model grids")
    args = p.parse_args()
    bounds = args.rate_range
    if bounds and not (np.isfinite(bounds).all() and 0 <= bounds[0] < bounds[1]):
        p.error("--rate-range requires two increasing nonnegative finite values")
    spec = json.loads(args.manifest.read_text())
    points, seen = [], set()
    for row in spec["points"]:
        masses = tuple(row[k] for k in ("a0", "a1"))
        if masses in seen or not np.isfinite(masses).all() or min(masses) <= 0:
            raise ValueError(f"Duplicate or invalid mass point: {masses}")
        seen.add(masses)
        rate, br = expected_limits(args.manifest.parent / row["fit"], spec["template_pb"],
                                   spec["wh_pb"], spec["w_leptonic_br"], spec["rmax"])
        points.append(dict(a0=masses[0], a1=masses[1], rate_pb=rate.tolist(),
                           branching_limit=br.tolist()))
    if not points:
        raise ValueError("No mass points")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "limits.json").write_text(json.dumps(points, indent=2), encoding="utf8")
    ref_pb = spec["wh_pb"] * spec["w_leptonic_br"]
    for field, name, label, scale in [
        ("rate_pb", "rate", "Signal cross section [pb]", 1),
        ("branching_limit", "branching_fraction", r"Signal rate / $\sigma_{\mathrm{ref}}$", ref_pb),
    ]:
        limits = tuple(v / scale for v in bounds) if bounds else None
        render(points, field, "Median expected 95% limit: " + label, args.output / (name + ".png"),
               limits, args.model_label, args.sample_label)


if __name__ == "__main__":
    main()
