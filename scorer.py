"""Smooths one person's cues and turns them into an engagement probability."""
import json
import math
import os

import config as C


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def load_weights(path="weights.json", use_file=True):
    """Trained weights from train.py if present, else the defaults in config.py."""
    if use_file and os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        w = {k: float(data["weights"].get(k, C.WEIGHTS[k])) for k in C.CUE_NAMES}
        return w, float(data["bias"]), f"trained ({path})"
    return dict(C.WEIGHTS), C.BIAS, "default (config.py)"


class EngagementScorer:
    def __init__(self, weights, bias):
        self.weights, self.bias = weights, bias
        self.smoothed = {k: 0.0 for k in C.CUE_NAMES}
        self.contributions = {k: 0.0 for k in C.CUE_NAMES}
        self.fresh = True          # first update seeds the smoother instead of easing in from 0
        self.score = 0.5
        self.target = 0.5

    def update(self, cues, dt):
        a = 1.0 if self.fresh else 1.0 - math.exp(-dt / C.FEATURE_EMA_TAU)
        self.fresh = False
        for k in C.CUE_NAMES:
            self.smoothed[k] += a * (cues[k] - self.smoothed[k])
        self.contributions = {k: self.weights[k] * self.smoothed[k] for k in C.CUE_NAMES}
        self.target = sigmoid(self.bias + sum(self.contributions.values()))
        # fast up, slow down: one real smile counts, and it doesn't vanish the moment they stop
        tau = C.RISE_TAU if self.target > self.score else C.FALL_TAU
        self.score += (1.0 - math.exp(-dt / tau)) * (self.target - self.score)
        return self.score

    def drift_to_unknown(self, dt):
        self.score += (1.0 - math.exp(-dt / C.LOST_TAU)) * (0.5 - self.score)
        return self.score

    def top_reasons(self, n=3):
        items = sorted(self.contributions.items(), key=lambda kv: kv[1])
        neg = [(k, v) for k, v in items if v < -0.05][:n]
        pos = [(k, v) for k, v in reversed(items) if v > 0.05][:n]
        return pos, neg
