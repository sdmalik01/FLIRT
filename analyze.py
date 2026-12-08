"""
Graphs + summary from a session log.

    python analyze.py                       # latest logs/session_*.csv
    python analyze.py logs/session_20261208_231500.csv

Writes into logs/<session>_report/:
    score_timeline.png      every person's engagement over time, with level bands
    level_share.png         how long each person spent in each level
    cues_P<id>.png          heatmap: which cues pushed each person's score up/down, over time
    summary.csv             one row per person
"""
import argparse
import csv
import glob
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C
from scorer import load_weights

LEVEL_NAMES = [lv[1] for lv in reversed(C.LEVELS)]                 # index 0..4
LEVEL_HEX = [C.bgr_hex(lv[3]) for lv in reversed(C.LEVELS)]


def load(path):
    people = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            d = people[int(row["person"])]
            d["t"].append(float(row["t"]))
            d["score"].append(float(row["score"]))
            d["level_idx"].append(int(row["level_idx"]))
            for k in C.CUE_NAMES:
                d[k].append(float(row[k]))
    return {pid: {k: np.array(v) for k, v in d.items()} for pid, d in people.items()}


def with_gaps(t, y, gap=1.0):
    """Insert NaN where the person was out of view so lines don't bridge the gap."""
    if len(t) < 2:
        return t, y
    br = np.where(np.diff(t) > gap)[0]
    return np.insert(t, br + 1, np.nan), np.insert(y.astype(float), br + 1, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", help="session CSV (default: newest in logs/)")
    args = ap.parse_args()
    path = args.log or max(glob.glob(os.path.join(C.LOG_DIR, "session_*.csv")), default=None, key=os.path.getmtime)
    if not path:
        raise SystemExit("No logs found - run flirt.py first.")
    data = load(path)
    if not data:
        raise SystemExit(f"{path} has no rows yet.")
    out = os.path.splitext(path)[0] + "_report"
    os.makedirs(out, exist_ok=True)
    weights, bias, wsrc = load_weights()
    pcol = lambda pid: C.bgr_hex(C.person_colour(pid))
    ids = sorted(data)
    plt.rcParams.update({"figure.dpi": 120, "font.size": 9})

    # ---- 1. score timeline
    fig, ax = plt.subplots(figsize=(11, 4.2))
    bounds = [1.0] + [lv[0] for lv in C.LEVELS]
    for i, lv in enumerate(C.LEVELS):
        ax.axhspan(bounds[i + 1] * 100, bounds[i] * 100, color=C.bgr_hex(lv[3]), alpha=0.10, lw=0)
        ax.text(1.005, (bounds[i] + bounds[i + 1]) * 50, lv[1], transform=ax.get_yaxis_transform(),
                va="center", fontsize=8, color=C.bgr_hex(lv[3]))
    for pid in ids:
        t, s = with_gaps(data[pid]["t"], data[pid]["score"] * 100)
        ax.plot(t, s, color=pcol(pid), lw=1.8, label=f"P{pid}")
    ax.set(ylim=(0, 100), xlabel="time (s)", ylabel="engagement (%)",
           title=f"Engagement over time - {os.path.basename(path)}")
    ax.legend(loc="upper left", ncol=len(ids), frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "score_timeline.png"))
    plt.close(fig)

    # ---- 2. time share per level
    fig, ax = plt.subplots(figsize=(8, 0.6 + 0.55 * len(ids)))
    for row, pid in enumerate(ids):
        lv = data[pid]["level_idx"]
        left = 0.0
        for k in range(4, -1, -1):
            share = np.mean(lv == k) * 100 if len(lv) else 0
            ax.barh(row, share, left=left, color=LEVEL_HEX[k], label=LEVEL_NAMES[k] if row == 0 else None)
            if share >= 7:
                ax.text(left + share / 2, row, f"{share:.0f}%", ha="center", va="center", fontsize=8)
            left += share
    ax.set_yticks(range(len(ids)), [f"P{p}" for p in ids])
    ax.set(xlim=(0, 100), xlabel="% of time in view")
    ax.invert_yaxis()
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=8)
    fig.suptitle("Time spent in each level", y=1.0 + 0.04 * (3 - min(len(ids), 3)))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "level_share.png"), bbox_inches="tight")
    plt.close(fig)

    # ---- 3. cue influence heatmaps (weight x cue), one per person
    for pid in ids:
        d = data[pid]
        M = np.array([weights[k] * d[k] for k in C.CUE_NAMES])
        lim = max(1.0, np.abs(M).max())
        fig, ax = plt.subplots(figsize=(11, 4.4))
        t = d["t"]
        im = ax.imshow(M, aspect="auto", cmap="RdYlGn", vmin=-lim, vmax=lim, interpolation="nearest",
                       extent=(t[0], t[-1] if len(t) > 1 else t[0] + 1, len(C.CUE_NAMES) - 0.5, -0.5))
        ax.set_yticks(range(len(C.CUE_NAMES)), C.CUE_NAMES)
        ax.set(xlabel="time (s)", title=f"P{pid}: what pushed the score (green = up, red = down)")
        fig.colorbar(im, ax=ax, label="influence (weight x cue)", pad=0.01)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"cues_P{pid}.png"))
        plt.close(fig)

    # ---- 4. summary
    rows = []
    for pid in ids:
        d = data[pid]
        dt = 1.0 / C.LOG_HZ
        lv = d["level_idx"]
        infl = {k: float(np.mean(weights[k] * d[k])) for k in C.CUE_NAMES}
        up = max(infl, key=infl.get)
        down = min(infl, key=infl.get)
        rows.append({
            "person": f"P{pid}",
            "seconds_in_view": round(len(d["t"]) * dt, 1),
            "mean_pct": round(float(np.mean(d["score"])) * 100, 1),
            "peak_pct": round(float(np.max(d["score"])) * 100, 1),
            "pct_time_engaged_or_interested": round(float(np.mean(lv >= 3)) * 100, 1),
            "pct_time_losing_or_wrap": round(float(np.mean(lv <= 1)) * 100, 1),
            "main_positive_cue": up if infl[up] > 0 else "-",
            "main_negative_cue": down if infl[down] < 0 else "-",
        })
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"Session: {path}   (weights: {wsrc})\n")
    hdr = f"{'person':<7}{'in view':>9}{'mean':>7}{'peak':>7}{'engaged':>9}{'losing':>8}   main + / main - cue"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['person']:<7}{r['seconds_in_view']:>8}s{r['mean_pct']:>6}%{r['peak_pct']:>6}%"
              f"{r['pct_time_engaged_or_interested']:>8}%{r['pct_time_losing_or_wrap']:>7}%   "
              f"{r['main_positive_cue']} / {r['main_negative_cue']}")
    print(f"\nGraphs saved in {out}/")


if __name__ == "__main__":
    main()
