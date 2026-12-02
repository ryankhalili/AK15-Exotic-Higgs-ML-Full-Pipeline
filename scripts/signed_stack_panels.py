"""Render signed-yield templates with a shared legend and data/prediction panels.

Inputs contain physical per-bin counts, signed process yields, the full
prediction covariance, signal_by_mass and signal_display_multiplier. See
--help for the standalone configuration interface. Dependencies: NumPy,
Matplotlib and SciPy (central 68.27% Poisson count intervals).
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from scipy.stats import chi2


STYLE = {
    "TT": (r"$t\bar{t}$", "#e79776"),
    "ST": ("Single top", "#9bc9a1"),
    "WJets": (r"$W$ + jets", "#86b9df"),
    "QCD": ("Multijet (ABCD)", "#eec55e"),
    "DYJets": ("Drell-Yan", "#ac92c7"),
    "VV": ("Diboson", "#60b9b1"),
    "WH": (r"SM $WH\,(H\to b\bar{b})$", "#586484"),
}
SIGNAL_COLOR = "#a60036"
HATCH = dict(facecolor="none", edgecolor="#454545", hatch="////", linewidth=.5)


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass
class Stack:
    edges: np.ndarray
    parts: dict
    pred: np.ndarray
    data: np.ndarray
    cov: np.ndarray
    signal: np.ndarray
    scale: float

    @classmethod
    def load(cls, doc, mass):
        e = np.asarray(doc["edges"], dtype=float)
        require(e.ndim == 1 and len(e) > 1 and np.isfinite(e).all() and
                (np.diff(e) > 0).all(), "Invalid edges")
        n = len(e) - 1

        def vector(v):
            a = np.asarray(v, dtype=float)
            require(a.shape == (n,) and np.isfinite(a).all(), "Invalid yield vector")
            return a

        raw = {k: vector(v) for k, v in doc["processes"].items()}
        tt = {"TTToSemiLeptonic", "TTTo2L2Nu", "TTToHadronic"}
        if "TT" not in raw:
            require(tt <= raw.keys(), "Incomplete top-pair channels")
            raw["TT"] = sum(raw.pop(k) for k in sorted(tt))
        require({"WHplus", "WHminus"} <= raw.keys() and "WH" not in raw, "WH charge census")
        raw["WH"] = raw.pop("WHplus") + raw.pop("WHminus")
        require(raw.keys() == STYLE.keys(), "Unexpected or missing background")
        pred, data = vector(doc["prediction"]), vector(doc["data"])
        np.testing.assert_allclose(sum(raw.values()), pred, rtol=2e-12, atol=1e-9)
        require(np.all(data >= 0) and np.array_equal(data, np.floor(data)), "Not count data")
        cov = np.asarray(doc["covariance"], dtype=float)
        require(cov.shape == (n, n) and np.isfinite(cov).all(), "Invalid covariance shape")
        np.testing.assert_allclose(cov, cov.T, rtol=1e-12, atol=1e-10)
        require((cov.diagonal() >= 0).all() and np.linalg.eigvalsh(cov).min() >=
                -1e-12 * max(1., cov.diagonal().max()), "Nonphysical covariance")
        scale = float(doc["signal_display_multiplier"])
        require(np.isfinite(scale) and scale > 0, "Invalid signal scale")
        return cls(e, raw, pred, data, cov, vector(doc["signal_by_mass"][mass]), scale)

    def rebin(self, edges):
        """Project aligned adjacent bins, including their off-diagonal covariance."""
        edges = np.asarray(edges, dtype=float)
        idx = np.searchsorted(self.edges, edges)
        require(len(idx) >= 2 and idx[0] == 0 and idx[-1] == len(self.pred) and
                (np.diff(idx) > 0).all() and np.array_equal(self.edges[idx], edges),
                "Display edges must partition the native bins")
        p = np.zeros((len(idx) - 1, len(self.pred)))
        for row, (lo, hi) in enumerate(zip(idx, idx[1:])):
            p[row, lo:hi] = 1
        return Stack(edges, {k: p @ v for k, v in self.parts.items()}, p @ self.pred,
                     p @ self.data, p @ self.cov @ p.T, p @ self.signal, self.scale)


def poisson_errors(count):
    tail = (1 - .682689492137) / 2
    lo = np.zeros_like(count, dtype=float)
    use = count > 0
    lo[use] = chi2.ppf(tail, 2 * count[use]) / 2
    hi = chi2.isf(tail, 2 * (count + 1)) / 2
    return np.array([count - lo, hi - count])


def _counts(y, _):
    return f"{y / 1000:g}k" if abs(y) >= 1000 else f"{y:g}"


def draw(ax, rr, stack, spec, scale):
    d = stack
    e = d.edges
    if spec.get("ticks") is not None:
        require(len(spec["ticks"]) == len(d.pred), "One category label required per bin")
        e = np.arange(len(d.edges), dtype=float)
    x = (e[1:] + e[:-1]) / 2
    pos, neg = np.zeros_like(x), np.zeros_like(x)
    for k, (_, color) in STYLE.items():
        v = d.parts[k]
        for side, bottom in ((np.maximum(v, 0), pos), (np.minimum(v, 0), neg)):
            if np.any(side):
                ax.stairs(bottom + side, e, baseline=bottom, fill=True, color=color, linewidth=0)
                bottom += side
    np.testing.assert_allclose(pos + neg, d.pred, atol=1e-9)
    err = np.sqrt(d.cov.diagonal())
    ax.stairs(d.pred, e, baseline=None, color="#31363a", lw=1)
    ax.stairs(d.pred + err, e, baseline=d.pred - err, fill=True, **HATCH)
    line = ax.stairs(d.signal * d.scale, e, baseline=None, color=SIGNAL_COLOR, lw=2.6, zorder=4)
    line.set_path_effects([pe.Stroke(linewidth=4.5, foreground="white"), pe.Normal()])
    errs = poisson_errors(d.data)
    point = dict(fmt="o", ms=4.5, color="#151719", elinewidth=1.1, capsize=1.8, zorder=5)
    ax.errorbar(x, d.data, yerr=errs, **point)
    top = max(pos.max(), (d.pred + err).max(), (d.data + errs[1]).max(), (d.signal*d.scale).max())
    low = min(neg.min(), (d.pred - err).min(), (d.signal*d.scale).min(), 0.)
    if scale == "signed-log":
        ax.set_yscale("symlog", linthresh=10, linscale=.45)
        ax.set_ylim(low*1.7 if low < 0 else -1, top*1.65)
        ticks = [-10, 0, 100, 1000, 10000, 100000, 1000000]
        ax.set_yticks([t for t in ticks if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]])
    else:
        ax.set_ylim(min(low*1.1, -top*.018), top*1.10)
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(_counts))
    ax.axhline(0, color="#686c70", lw=.6)
    ax.set_ylabel("Events / bin" if scale == "linear" else "Events / bin (signed log)")
    ax.tick_params(labelbottom=False)
    ax.set_title(spec["title"], loc="left", fontsize=17, weight="semibold", pad=8)

    valid = d.pred > 0
    require(valid.any(), "No defined data/prediction ratios")
    ratio = d.data[valid] / d.pred[valid]
    bars = errs[:, valid] / d.pred[valid]
    rel = np.divide(err, d.pred, out=np.full_like(err, np.nan), where=valid)
    rr.stairs(1+rel, e, baseline=1-rel, fill=True, color="#c6cbd0", linewidth=0)
    rr.axhline(1, color="#41454b", lw=.95)
    rr.errorbar(x[valid], ratio, yerr=bars, **point)
    lo = min(.76, (ratio-bars[0]).min(), np.nanmin(1-rel))
    hi = max(1.24, (ratio+bars[1]).max(), np.nanmax(1+rel))
    rr.set_ylim(lo-.05*(hi-lo), hi+.05*(hi-lo))
    rr.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    rr.set_ylabel("Data / pred.")
    rr.set_xlabel(spec["xlabel"], labelpad=5)
    if spec.get("ticks") is not None:
        rr.set_xticks(x, spec["ticks"], rotation=spec.get("rotate", 0))
        rr.tick_params(axis="x", labelsize=spec.get("ticksize", 12))
    elif spec.get("xticks") is not None:
        rr.set_xticks(spec["xticks"])
    for a in (ax, rr):
        a.set_xlim(e[0], e[-1])
        a.tick_params(direction="in", top=True, right=True)
        for spine in a.spines.values():
            spine.set_color("#53595e")


def render(panels, output, *, lumi_pb, signal_label, scale="linear",
           selection="DeepJet tagged  |  Region A", dpi=160):
    require(len(panels) in (1, 2) and scale in ("linear", "signed-log"), "Invalid layout")
    require(np.isfinite(lumi_pb) and lumi_pb > 0, "Invalid exposure")
    s = panels[0][0]
    require(all(d.scale == s.scale for d, _ in panels), "Shared signal legend has unequal scales")
    n = len(panels)
    with plt.rc_context({"font.family":"DejaVu Sans", "font.size":13, "axes.labelsize":15,
                         "mathtext.fontset":"dejavusans", "hatch.linewidth":.55}):
        fig, axes = plt.subplots(2, n, figsize=(16 if n == 2 else 9, 8), squeeze=False,
                                sharex="col", gridspec_kw={"height_ratios":(3.15, 1)})
        left = .066 if n == 2 else .125
        fig.subplots_adjust(left=left, right=.98 if n == 2 else .97,
                            bottom=.155, top=.745 if n == 2 else .70, wspace=.23, hspace=.065)
        fig.text(left, .962, selection, weight="semibold", fontsize=16 if n==2 else 13, va="center")
        fig.text(.98 if n==2 else .97, .962, rf"{lumi_pb/1000:.2f} fb$^{{-1}}$ (13 TeV)",
                 ha="right", va="center", fontsize=15 if n==2 else 12.5)
        handles = [Line2D([], [], ls="", marker="o", color="#151719", ms=5, label="Data")]
        handles += [Patch(facecolor=c, label=label) for label, c in STYLE.values()]
        handles += [Patch(**HATCH, label="Pred. stat."),
                    Line2D([], [], color=SIGNAL_COLOR, lw=2.8,
                           label=signal_label + r" $\times$" + f"{s.scale:g}")]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .918),
                   ncols=5 if n == 2 else 4, frameon=False, fontsize=14 if n==2 else 11.7,
                   columnspacing=1.6 if n==2 else 1.2, handlelength=1.5, handletextpad=.5)
        for col, (d, spec) in enumerate(panels):
            draw(axes[0,col], axes[1,col], d, spec, scale)
        if n == 2 and all(spec.get("match_y") for _, spec in panels):
            for row in axes:
                bounds = [a.get_ylim() for a in row]
                for a in row:
                    a.set_ylim(min(b[0] for b in bounds), max(b[1] for b in bounds))
        fig.savefig(output, dpi=dpi, facecolor="white")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path, help="JSON: panels [{file,title,xlabel}], lumi_pb, "
                   "mass, signal_label; optional selection, scale, ticks per panel")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    panels = []
    for spec in cfg["panels"]:
        doc = json.loads((a.config.parent / spec["file"]).read_bytes())
        if "luminosity_pb" in doc:
            require(np.isclose(doc["luminosity_pb"], cfg["lumi_pb"], rtol=1e-12, atol=0),
                    "Exposure differs from template")
        d = Stack.load(doc, cfg["mass"])
        if "display_edges" in spec:
            d = d.rebin(spec["display_edges"])
        panels.append((d, spec))
    render(panels, a.output, **{k:cfg[k] for k in
           ("lumi_pb", "signal_label", "scale", "selection") if k in cfg})


if __name__ == "__main__":
    main()
