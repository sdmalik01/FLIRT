"""
Fit the cue weights to your own labelled recordings.

    python flirt.py               press 1-5 (or the web buttons) for the level you act;
                                  do it alone in frame, a few separate sessions
    python train.py               -> prints accuracy, writes weights.json

Labels 1..5 become soft targets 0, .25, .5, .75, 1 so they line up with the
level thresholds in config.py. Frames in the first second after you change
label are dropped (the smoothed cues haven't caught up yet).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from scipy.optimize import minimize

import config as C

SETTLE_S = 1.0


def load(folder):
    """Rows you labelled (label 1..5) from the session logs, after each label settled."""
    X, y, groups = [], [], []
    files = sorted(glob.glob(os.path.join(folder, "session_*.csv")))
    used = []
    for path in files:
        xs, ys = [], []
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if int(row.get("label") or 0) <= 0 or float(row.get("t_since_label") or 0) < SETTLE_S:
                    continue
                xs.append([float(row[k]) for k in C.CUE_NAMES])
                ys.append((int(row["label"]) - 1) / 4.0)
        if xs:
            X.append(np.array(xs))
            y.append(np.array(ys))
            groups.append(np.full(len(xs), len(used)))
            used.append(path)
    if not X:
        raise SystemExit(f"No labelled rows in {folder}/ - run flirt.py and press 1-5 (or use the "
                         "label buttons on the web page) while acting each level.")
    return np.vstack(X), np.concatenate(y), np.concatenate(groups), used


def fit(X, y, prior_strength):
    """Soft-label logistic regression (labels 1..5 -> targets 0..1).
    The weights are pulled toward the hand-tuned defaults in config.py instead of
    toward zero, so cues you never acted out while recording keep their default
    meaning rather than being switched off."""
    w0 = np.array([C.WEIGHTS[k] for k in C.CUE_NAMES])
    theta0 = np.concatenate([w0, [C.BIAS]])

    def loss(theta):
        w, b = theta[:-1], theta[-1]
        z = X @ w + b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        ce = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
        reg = prior_strength * np.sum((w - w0) ** 2)
        grad_z = (p - y) / len(y)
        grad = np.concatenate([X.T @ grad_z + 2 * prior_strength * (w - w0), [grad_z.sum()]])
        return ce + reg, grad

    res = minimize(loss, theta0, jac=True, method="L-BFGS-B")
    return res.x[:-1], res.x[-1]


def predict(X, w, b):
    return 1 / (1 + np.exp(-(X @ w + b)))


def level_idx(p):
    return np.array([C.level_for(v)[0] for v in p])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=C.LOG_DIR)
    ap.add_argument("--prior", type=float, default=0.003,
                    help="how strongly weights stay near the config.py defaults")
    ap.add_argument("--out", default="weights.json")
    args = ap.parse_args()

    X, y, groups, files = load(args.data)
    true_lvl = np.rint(y * 4).astype(int)
    print(f"{len(files)} session(s), {len(y)} frames after settling")
    for k in range(5):
        print(f"  label {k + 1} ({C.LEVELS[4 - k][1]:<15}): {np.sum(true_lvl == k)} frames")

    # honest accuracy: train on other sessions, test on the held-out one
    uniq = np.unique(groups)
    if len(uniq) >= 2:
        hits, near, mae, n = 0, 0, 0.0, 0
        for g in uniq:
            tr, te = groups != g, groups == g
            if len(np.unique(np.rint(y[tr] * 4))) < 2:
                continue
            w, b = fit(X[tr], y[tr], args.prior)
            p = predict(X[te], w, b)
            pl = level_idx(p)
            hits += np.sum(pl == true_lvl[te])
            near += np.sum(np.abs(pl - true_lvl[te]) <= 1)
            mae += np.sum(np.abs(p - y[te]))
            n += te.sum()
        if n:
            print(f"\nLeave-one-session-out:  exact level {hits / n:.0%}   "
                  f"within one level {near / n:.0%}   mean |score - target| {mae / n:.2f}")
    else:
        print("\n(Record at least 2 sessions to get a held-out accuracy estimate.)")

    w, b = fit(X, y, args.prior)
    weights = {k: round(float(v), 4) for k, v in zip(C.CUE_NAMES, w)}
    with open(args.out, "w") as f:
        json.dump({"bias": round(float(b), 4), "weights": weights,
                   "sessions": [os.path.basename(p) for p in files]}, f, indent=2)

    print(f"\nWeights written to {args.out}  (bias {b:+.2f})")
    for k, v in sorted(weights.items(), key=lambda kv: -abs(kv[1])):
        print(f"  {k:<15}{v:+7.2f}   (default {C.WEIGHTS[k]:+.1f})")
    print("\nCues you never acted out keep (roughly) their default weight. "
          "Raise --prior to trust the defaults more, lower it to trust your data more.")


if __name__ == "__main__":
    main()
