"""
MediaPipe output (face blendshapes + head pose + body pose) -> engagement cues.
No neutral-face calibration: expressions are read against fixed rest values,
distance and body turn against each person's own recent history.
"""
import math
from collections import deque

import numpy as np

import config as C

# pose landmark indices
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
# face mesh: outer eye corners
L_EYE_OUT, R_EYE_OUT = 33, 263


def clip01(x):
    return float(min(1.0, max(0.0, x)))


def head_angles(matrix):
    """Yaw/pitch (deg) from MediaPipe's facial transformation matrix; frontal = (0, 0)."""
    R = np.asarray(matrix, dtype=float)[:3, :3]
    fx, fy, fz = R[:, 2]
    yaw = math.degrees(math.atan2(fx, abs(fz)))
    pitch = C.PITCH_SIGN * math.degrees(math.atan2(fy, math.hypot(fx, fz)))
    return yaw, pitch


def raw_measurements(blendshapes, matrix, face_landmarks, pose_landmarks, frame_w, frame_h):
    """One face in one frame -> dict of raw numbers."""
    b = {c.category_name: c.score for c in blendshapes}
    avg = lambda a, z: 0.5 * (b.get(a, 0.0) + b.get(z, 0.0))

    yaw, pitch = head_angles(matrix)
    le, re = face_landmarks[L_EYE_OUT], face_landmarks[R_EYE_OUT]
    eye_dist = math.hypot((le.x - re.x) * frame_w, (le.y - re.y) * frame_h)

    raw = {
        "smile": avg("mouthSmileLeft", "mouthSmileRight"),
        "cheek": avg("cheekSquintLeft", "cheekSquintRight"),
        "eye_squint": avg("eyeSquintLeft", "eyeSquintRight"),
        "brow_up": 0.5 * b.get("browInnerUp", 0.0) + 0.5 * avg("browOuterUpLeft", "browOuterUpRight"),
        "brow_down": avg("browDownLeft", "browDownRight"),
        "frown": avg("mouthFrownLeft", "mouthFrownRight"),
        "press": avg("mouthPressLeft", "mouthPressRight"),
        "jaw": b.get("jawOpen", 0.0),
        "blink": avg("eyeBlinkLeft", "eyeBlinkRight"),
        # eye rotation inside the head, signed like yaw / pitch
        "gaze_h": avg("eyeLookOutLeft", "eyeLookInRight") - avg("eyeLookInLeft", "eyeLookOutRight"),
        "gaze_v": avg("eyeLookUpLeft", "eyeLookUpRight") - avg("eyeLookDownLeft", "eyeLookDownRight"),
        "yaw": yaw,
        "pitch": pitch,
        "face_size": eye_dist / max(frame_w, 1),
        "shoulder_ratio": None,
        "arms_crossed": 0.0,
    }

    if pose_landmarks is not None:
        p = pose_landmarks
        vis = lambda *ids: all(getattr(p[i], "visibility", 1.0) > 0.5 for i in ids)
        if vis(L_SH, R_SH) and eye_dist > 0:
            sw = math.hypot((p[L_SH].x - p[R_SH].x) * frame_w, (p[L_SH].y - p[R_SH].y) * frame_h)
            raw["shoulder_ratio"] = sw / eye_dist      # shrinks when the body turns away
        if vis(L_EL, R_EL, L_WR, R_WR):
            d = lambda i, j: math.hypot(p[i].x - p[j].x, p[i].y - p[j].y)
            crossed = d(L_WR, R_EL) < d(L_WR, L_EL) and d(R_WR, L_EL) < d(R_WR, R_EL)
            raw["arms_crossed"] = 1.0 if crossed else 0.0
    return raw


def _oscillations(values, min_amp):
    """Direction reversals of a signal around its mean that exceed min_amp."""
    if len(values) < 5:
        return 0, 0.0
    v = np.asarray(values) - np.mean(values)
    rng = float(v.max() - v.min())
    signs, count = [], 0
    for x in v:
        if abs(x) >= min_amp:
            s = 1 if x > 0 else -1
            if signs and s != signs[-1]:
                count += 1
            signs.append(s)
    return count, rng


def _trim(dq, t, window):
    while dq and t - dq[0][0] > window:
        dq.popleft()


class CueExtractor:
    """Per-person: raw measurements + short history -> cue dict (config.CUE_NAMES)."""

    def __init__(self):
        self.history = deque()     # (t, yaw, pitch, eye_contact)
        self.sizes = deque()       # (t, face_size)
        self.shoulders = deque()   # (t, shoulder_ratio)
        self.jaw_open_since = None
        self.eye = (0.0, 0.0)       # last eye rotation (yaw, pitch) in degrees

    def compute(self, raw, t):
        R, S = C.EXPR_REST, C.EXPR_SPAN
        lvl = lambda k, span: clip01((raw[k] - R[k]) / span)
        cues = {}

        # --- smiles: Duchenne = mouth AND cheeks/eyes; any smile still counts as social
        smile = lvl("smile", S["smile"])
        raise_ = max(lvl("cheek", S["cheek"]), lvl("eye_squint", S["eye_squint"]))
        cues["duchenne_smile"] = min(smile, raise_)
        cues["social_smile"] = max(0.0, smile - cues["duchenne_smile"])

        # --- head direction, and where they actually look (head + eyes)
        dyaw = raw["yaw"] - C.CAMERA_YAW_OFFSET
        dpitch = raw["pitch"] - C.CAMERA_PITCH_OFFSET
        cues["facing"] = math.exp(-(dyaw ** 2 + dpitch ** 2) / (2 * C.FACING_SIGMA_DEG ** 2))
        if raw["blink"] < 0.5:     # eyes read as "down" during a blink: hold the last value
            self.eye = (C.EYE_DEG_PER_UNIT * raw["gaze_h"],
                        C.EYE_DEG_PER_UNIT * (raw["gaze_v"] - C.GAZE_V_REST))
        gyaw, gpitch = dyaw + self.eye[0], dpitch + self.eye[1]
        cues["eye_contact"] = math.exp(-(gyaw ** 2 + gpitch ** 2) / (2 * C.EYE_CONTACT_SIGMA_DEG ** 2))
        cues["look_down"] = clip01((-gpitch - C.LOOK_DOWN_START_DEG) /
                                   (C.LOOK_DOWN_FULL_DEG - C.LOOK_DOWN_START_DEG))

        # --- history-based cues
        self.history.append((t, dyaw, dpitch, cues["eye_contact"]))
        _trim(self.history, t, max(C.LOOK_AWAY_WINDOW, C.NOD_WINDOW))
        la = [h for h in self.history if t - h[0] <= C.LOOK_AWAY_WINDOW]
        cues["look_away"] = sum(h[3] < 0.35 for h in la) / max(len(la), 1)

        recent = [h for h in self.history if t - h[0] <= C.NOD_WINDOW]
        p_osc, p_rng = _oscillations([h[2] for h in recent], 2.0)
        y_osc, y_rng = _oscillations([h[1] for h in recent], 2.5)
        cues["nod"] = clip01((p_osc - 1) / 3) if p_rng > 5 and p_rng > 1.5 * y_rng else 0.0
        cues["head_shake"] = clip01((y_osc - 1) / 3) if y_rng > 6 and y_rng > 1.5 * p_rng else 0.0

        # --- other face cues
        cues["brow_raise"] = lvl("brow_up", S["brow_up"])
        # a real smile pulls the brows down and presses the lips: don't read that as negative
        cues["lip_press"] = lvl("press", S["press"]) * (1.0 - smile)
        cues["frown"] = clip01(max(raw["frown"] - R["frown"],
                                   0.7 * (raw["brow_down"] - R["brow_down"])) / S["frown"]) * (1.0 - smile)
        if raw["jaw"] > 0.6 and smile < 0.3:
            self.jaw_open_since = self.jaw_open_since or t
        else:
            self.jaw_open_since = None
        cues["yawn"] = 1.0 if self.jaw_open_since and t - self.jaw_open_since >= C.YAWN_HOLD else 0.0

        # --- moving closer / away: face size vs this person's last few seconds
        older = [s for (ts, s) in self.sizes if t - ts > 0.5]
        cues["lean_in"] = (float(np.clip(math.log(raw["face_size"] / np.median(older)) / 0.25, -1, 1))
                           if len(older) >= 10 else 0.0)
        self.sizes.append((t, raw["face_size"]))
        _trim(self.sizes, t, C.LEAN_REF_WINDOW)

        # --- body: shoulders vs this person's most frontal recent view
        cues["body_turned"] = 0.0
        if raw["shoulder_ratio"] is not None:
            self.shoulders.append((t, raw["shoulder_ratio"]))
            _trim(self.shoulders, t, C.BODY_REF_WINDOW)
            if len(self.shoulders) >= 15:
                ref = np.percentile([s for _, s in self.shoulders], 90)
                cues["body_turned"] = clip01((1 - raw["shoulder_ratio"] / ref) / 0.35)
        cues["arms_crossed"] = raw["arms_crossed"]

        return {k: float(cues.get(k, 0.0)) for k in C.CUE_NAMES}
