#!/usr/bin/env python3
"""README figures for the wave-1 webcam report, drawn ONLY from the
aggregate number files (never from the database).

Inputs (paths relative to --root, the repository root):
  paper/report/wave1_numbers.json   wave-1 tracking numbers
  paper/report/ml_feasibility.json  feature reliability, confounds, AUC

Outputs (next to this script):
  readme_aggregates.json      binned distributions and threshold counts.
                              Written when wave1_numbers.json still holds
                              its per-student array; read back otherwise,
                              so the published repository needs only
                              aggregates.
  fig_readme_validation.png   (a) start validation error, (b) tracking rate
  fig_readme_features.png     (a) set-up vs learner correlations, (b) AUC

Usage:
  python images/make_readme_figures.py [--root .]
Needs numpy and matplotlib only.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

HERE = Path(__file__).resolve().parent

# reference palette (dataviz skill, light mode)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
DIVERGING = LinearSegmentedColormap.from_list(
    "bgr", ["#2a78d6", "#f0efec", "#e34948"])

E_BINS = np.round(np.arange(0.0, 0.525, 0.025), 3)      # validation error
HZ_BINS = np.arange(10, 32, 1.0)                        # tracking rate
SPACING_KEYS = (("half option spacing", "half_pitch"),
                ("option spacing", "option_pitch"),
                ("question centre to option A", "question_to_A"))


def style() -> None:
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "savefig.bbox": "tight",
        "text.color": INK, "axes.titlecolor": INK,
    })


def aggregates(root: Path) -> dict:
    """Binned distributions; computed from the per-student array when it
    is present, otherwise read from readme_aggregates.json."""
    n = json.loads((root / "paper/report/wave1_numbers.json").read_text())
    out_file = HERE / "readme_aggregates.json"
    students = n.get("students")
    if not students:
        return json.loads(out_file.read_text())
    e0 = [s["e0"] for s in students if s["e0"] is not None]
    hz = [s["hz"] for s in students if s["hz"] is not None and s["hz"] > 0]
    lay = n["layout"]
    agg = {
        "source": "paper/report/wave1_numbers.json (per-student array)",
        "n_joined": n["n_joined"],
        "val_error": {
            "n": len(e0), "median": round(st.median(e0), 3),
            "min": round(min(e0), 3), "max": round(max(e0), 3),
            "bins": E_BINS.tolist(),
            "counts": np.histogram(e0, bins=E_BINS)[0].tolist(),
            "below": {k: sum(1 for e in e0 if e < lay[k])
                      for _, k in SPACING_KEYS},
            "below_0.10": sum(1 for e in e0 if e < 0.10),
        },
        "track_hz": {
            "n": len(hz), "median": round(st.median(hz), 1),
            "min": round(min(hz), 1), "max": round(max(hz), 1),
            "bins": HZ_BINS.tolist(),
            "counts": np.histogram(hz, bins=HZ_BINS)[0].tolist(),
        },
        "layout": lay,
        "losses": {"no_gaze": sum(1 for s in students if s["hz"] == 0),
                   "no_validation": sum(1 for s in students
                                        if s["hz"] is None)},
        "portrait_streams": sum(1 for s in students if s["res"] == "480×640"),
    }
    out_file.write_text(json.dumps(agg, indent=1, ensure_ascii=False))
    return agg


def hist(ax, bins, counts, color):
    bins = np.asarray(bins, dtype=float)
    w = bins[1] - bins[0]
    ax.bar(bins[:-1], counts, width=w * 0.86, align="edge", color=color,
           edgecolor="none", zorder=2)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def fig_validation(agg: dict) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.7),
                               gridspec_kw={"width_ratios": [1.25, 1]})
    v = agg["val_error"]
    hist(a, v["bins"], v["counts"], BLUE)
    top = max(v["counts"]) + 6
    a.set_ylim(0, top)
    a.yaxis.set_major_locator(MaxNLocator(integer=True))
    lay = agg["layout"]
    refs = [(lay[k], short, INK2, 0.9) for (_, k), short in
            zip(SPACING_KEYS, ("½ spacing", "spacing", "Q → A"))]
    refs.append((v["median"], "median", ORANGE, 2.0))
    for x, short, color, lw in refs:
        a.axvline(x, color=color, lw=lw, zorder=3)
        a.text(x + 0.004, top - 0.3, f"{short} {x:.3f}", rotation=90,
               fontsize=7, color=INK2, va="top", ha="left")
    a.set_xlim(0, 0.52)
    a.set_xlabel("start validation error e (window-normalised)")
    a.set_ylabel("students")
    a.set_title(f"(a) Validation error, n = {v['n']}", loc="left")

    h = agg["track_hz"]
    hist(b, h["bins"], h["counts"], BLUE)
    topb = max(h["counts"]) + 6
    b.set_ylim(0, topb)
    b.yaxis.set_major_locator(MaxNLocator(integer=True))
    b.axvline(30, color=INK2, lw=0.9, zorder=3)
    b.text(29.6, topb - 0.3, "30 Hz client cap;\ncameras reported\n30 fps",
           fontsize=7, color=INK2, va="top", ha="right")
    b.axvline(h["median"], color=ORANGE, lw=2, zorder=3)
    b.text(h["median"] - 0.2, topb - 0.3, f"median {h['median']:g} Hz",
           rotation=90, fontsize=7, color=INK2, va="top", ha="right")
    b.set_xlim(10, 31)
    b.set_xlabel("tracking rate during start validation (Hz)")
    b.set_ylabel("students")
    b.set_title(f"(b) Tracking rate, n = {h['n']}", loc="left")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(HERE / "fig_readme_validation.png", dpi=220)
    plt.close(fig)


def fig_features(ml: dict) -> None:
    feats = ml["setup_and_score"]["features"]
    order = ["tr", "mfix", "rr", "off", "fix"]
    rows = [feats[k]["name"] for k in order]
    cols = [("e", "error e"), ("hz", "rate (Hz)"), ("score", "score")]
    R = np.array([[feats[k][c]["rho"] for c, _ in cols] for k in order])
    P = np.array([[feats[k][c]["p"] for c, _ in cols] for k in order])

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.7),
                               gridspec_kw={"width_ratios": [1.05, 1]})
    a.imshow(R, cmap=DIVERGING, vmin=-0.6, vmax=0.6, aspect="auto")
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            mark = "*" if P[i, j] < 0.05 else ""
            a.text(j, i, f"{R[i, j]:+.2f}{mark}", ha="center", va="center",
                   fontsize=8, color=INK)
    a.set_xticks(range(len(cols)), [c for _, c in cols])
    a.set_yticks(range(len(rows)), rows)
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    a.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    a.grid(which="minor", color=SURFACE, lw=2)
    a.tick_params(which="minor", length=0)
    n = ml["setup_and_score"]["n"]
    a.set_title(f"(a) Spearman ρ per student, n = {n}\n"
                "* p < .05, uncorrected", loc="left")

    models = ml["prediction"]["models"]
    names = [m["model"] for m in models][::-1]
    auc = [m["auc"] for m in models][::-1]
    y = np.arange(len(names))
    b.hlines(y, 0.5, auc, color=GRID, lw=2, zorder=1)
    b.scatter(auc, y, s=46, color=BLUE, edgecolors=SURFACE, linewidths=2,
              zorder=3)
    for yy, v in zip(y, auc):
        b.text(v + 0.007, yy, f"{v:.3f}", va="center", fontsize=7.5, color=INK)
    b.set_yticks(y, names)
    b.set_xlim(0.5, 0.70)
    b.set_ylim(-0.6, len(names) - 0.4)
    b.axvline(0.5, color=AXIS, lw=0.9)
    b.xaxis.grid(True, color=GRID, lw=0.8)
    b.set_axisbelow(True)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_xlabel("AUC, answer correct (0.5 = chance)")
    pr = ml["prediction"]
    b.set_title(f"(b) Cross-validated AUC, {ml['n_rows']:,} answers\n"
                f"{pr['cv']}", loc="left")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(HERE / "fig_readme_features.png", dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parent),
                    help="repository root (default: parent of images/)")
    root = Path(ap.parse_args().root)
    style()
    agg = aggregates(root)
    fig_validation(agg)
    ml = json.loads((root / "paper/report/ml_feasibility.json").read_text())
    fig_features(ml)
    print(json.dumps({k: agg[k] for k in ("val_error", "track_hz")},
                     indent=1)[:1200])


if __name__ == "__main__":
    main()
