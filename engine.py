"""
Multi-person pipeline:  BGR frame -> list of people, each with a stable ID,
their own cue history and their own engagement score.
"""
import math
import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import config as C
from features import CueExtractor, raw_measurements
from scorer import EngagementScorer, load_weights


def ensure_model(url):
    os.makedirs(C.MODEL_DIR, exist_ok=True)
    path = os.path.join(C.MODEL_DIR, url.rsplit("/", 1)[-1])
    if not os.path.exists(path):
        print(f"Downloading {os.path.basename(path)} ...")
        urllib.request.urlretrieve(url, path)
    return path


def _base_options(path):
    with open(path, "rb") as f:            # bytes: avoids MediaPipe path issues on Windows
        return mp_python.BaseOptions(model_asset_buffer=f.read())


def _box(lms):
    xs, ys = [p.x for p in lms], [p.y for p in lms]
    return min(xs), min(ys), max(xs), max(ys)


class _LM:
    """Minimal landmark (x, y, z) used for faces found in a zoomed tile."""
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


def _face_landmarker(max_people):
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=_base_options(ensure_model(C.FACE_MODEL_URL)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=max_people,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5))


class Person:
    def __init__(self, pid, weights, bias, t):
        self.id = pid
        self.cue_extractor = CueExtractor()
        self.scorer = EngagementScorer(weights, bias)
        self.first_seen = self.last_seen = self.last_update = t
        self.visible = True
        self.box = None                 # normalised (x0, y0, x1, y1) in camera coordinates
        self.face_landmarks = None
        self.pose_landmarks = None
        self.raw = None
        self.cues = None
        self.slot = 0                   # position left-to-right, 1-based

    @property
    def center(self):
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2, (y0 + y1) / 2

    @property
    def width(self):
        return self.box[2] - self.box[0]

    @property
    def score(self):
        return self.scorer.score

    @property
    def level(self):
        return C.level_for(self.score) if self.visible and self.cues else C.UNKNOWN

    def summary(self):
        """Plain dict for the web page, logger and OLED."""
        idx, name, short, col = self.level
        pos, neg = self.scorer.top_reasons()
        return {
            "id": self.id, "slot": self.slot, "visible": self.visible,
            "score": round(self.score, 4), "pct": int(round(self.score * 100)),
            "level_idx": idx, "level": name, "short": short,
            "color": C.bgr_hex(col), "person_color": C.bgr_hex(C.person_colour(self.id)),
            "cues": {k: round(v, 3) for k, v in self.scorer.smoothed.items()},
            "contrib": {k: round(v, 3) for k, v in self.scorer.contributions.items()},
            "reasons": {"pos": pos, "neg": neg},
            "yaw": round(self.raw["yaw"], 1) if self.raw else None,
            "pitch": round(self.raw["pitch"], 1) if self.raw else None,
            "box": [round(v, 4) for v in self.box] if self.box else None,
            "seen_for": round(self.last_seen - self.first_seen, 1),
        }


class EngagementEngine:
    def __init__(self, use_pose=True, use_trained_weights=True, max_people=C.MAX_PEOPLE, mirror=False,
                 tiles=0):
        """tiles > 0: also search `tiles` overlapping zoomed slices of the frame, so faces
        smaller than ~10 % of the frame width (people further away) are still found.
        Costs roughly one extra face pass per tile."""
        self.mirror = mirror            # only affects left-to-right ordering
        self.max_people = max_people
        self.face = _face_landmarker(max_people)
        self.tiles = tiles
        self.tile_face = [_face_landmarker(max_people) for _ in range(tiles)]
        self.pose = None
        if use_pose:
            self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=_base_options(ensure_model(C.POSE_MODEL_URL)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=max_people))
        self.weights, self.bias, self.weights_source = load_weights(use_file=use_trained_weights)
        self.people = {}                # id -> Person
        self.last_ts_ms = -1

    def _new_id(self):
        pid = 1
        while pid in self.people:       # reuse the smallest free number: P1, P2, ...
            pid += 1
        return pid

    def _match(self, dets):
        """Greedy nearest match of detections to existing people (distance in face widths)."""
        pairs = []
        for pid, p in self.people.items():
            if p.box is None:
                continue
            pcx, pcy = p.center
            for j, (box, _) in enumerate(dets):
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                d = math.hypot(cx - pcx, cy - pcy) / max(p.width, box[2] - box[0], 1e-3)
                if d < C.MATCH_DIST:
                    pairs.append((d, pid, j))
        pairs.sort()
        used_p, used_d, matches = set(), set(), {}
        for d, pid, j in pairs:
            if pid not in used_p and j not in used_d:
                matches[j] = pid
                used_p.add(pid)
                used_d.add(j)
        return matches

    def process(self, frame_bgr, t=None):
        """Returns the list of people (Person objects), ordered left-to-right."""
        t = time.monotonic() if t is None else t
        h, w = frame_bgr.shape[:2]
        ts_ms = max(int(t * 1000), self.last_ts_ms + 1)
        self.last_ts_ms = ts_ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        fres = self.face.detect_for_video(image, ts_ms)
        poses = self.pose.detect_for_video(image, ts_ms).pose_landmarks if self.pose else []

        # faces: (landmarks, blendshapes, matrix)
        faces = list(zip(fres.face_landmarks, fres.face_blendshapes, fres.facial_transformation_matrixes))
        if self.tiles:
            faces = self._add_tile_faces(frame_bgr, ts_ms, faces)
        faces = sorted(faces, key=lambda f: -(_box(f[0])[2] - _box(f[0])[0]))[:self.max_people]

        dets = [(_box(f[0]), i) for i, f in enumerate(faces)]
        matches = self._match(dets)

        # pose -> face: the pose whose nose is closest to the face's nose
        def pose_for(face_lms, box):
            best, best_d = None, (box[2] - box[0]) * 1.0
            for pl in poses:
                d = math.hypot(pl[0].x - face_lms[1].x, pl[0].y - face_lms[1].y)
                if d < best_d:
                    best, best_d = pl, d
            return best

        seen = set()
        for j, (box, i) in enumerate(dets):
            pid = matches.get(j)
            if pid is None:
                pid = self._new_id()
                self.people[pid] = Person(pid, self.weights, self.bias, t)
            p = self.people[pid]
            seen.add(pid)
            face_lms, blend, matrix = faces[i]
            p.box, p.face_landmarks = box, face_lms
            p.pose_landmarks = pose_for(face_lms, box)
            p.raw = raw_measurements(blend, matrix, face_lms, p.pose_landmarks, w, h)
            p.cues = p.cue_extractor.compute(p.raw, t)
            dt = min(t - p.last_update, 0.5)
            p.scorer.update(p.cues, dt)
            p.visible, p.last_seen, p.last_update = True, t, t

        for pid in list(self.people):
            p = self.people[pid]
            if pid in seen:
                continue
            if t - p.last_seen > C.PERSON_TIMEOUT:
                del self.people[pid]
                continue
            p.visible = False
            p.scorer.drift_to_unknown(min(t - p.last_update, 0.5))
            p.last_update = t

        ordered = sorted(self.people.values(),
                         key=lambda p: (1 - p.center[0]) if self.mirror else p.center[0])
        for k, p in enumerate(ordered, 1):
            p.slot = k
        return ordered

    def _add_tile_faces(self, frame_bgr, ts_ms, faces):
        h, w = frame_bgr.shape[:2]
        tw = min(w, max(h, int(w / self.tiles * 1.3)))       # square-ish, overlapping slices
        step = (w - tw) / max(self.tiles - 1, 1)
        for k, lm in enumerate(self.tile_face):
            ox = int(round(k * step))
            crop = cv2.cvtColor(frame_bgr[:, ox:ox + tw], cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                               data=crop.copy()), ts_ms)
            for lms, blend, matrix in zip(res.face_landmarks, res.face_blendshapes,
                                          res.facial_transformation_matrixes):
                mapped = [_LM((p.x * tw + ox) / w, p.y, p.z) for p in lms]
                bx = _box(mapped)
                cx, fw = (bx[0] + bx[2]) / 2, bx[2] - bx[0]
                dup = any(abs((_box(f[0])[0] + _box(f[0])[2]) / 2 - cx) < 0.6 * fw
                          and abs((_box(f[0])[1] + _box(f[0])[3]) / 2 - (bx[1] + bx[3]) / 2) < 0.6 * fw
                          for f in faces)
                if not dup:
                    faces.append((mapped, blend, matrix))
        return faces

    def close(self):
        for lm in self.tile_face:
            lm.close()
        self.face.close()
        if self.pose:
            self.pose.close()
