"""
F.L.I.R.T - every tunable number lives here.

Score per person (logistic model):
    p = sigmoid(BIAS + sum(WEIGHTS[cue] * cue_value))
Cue values are 0..1 (lean_in is -1..1). Positive weight = "wants to talk",
negative = "wants out". train.py can fit these to your own recordings (weights.json).
"""

# ---------------------------------------------------------------- models
MODEL_DIR = "models"
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")

# ---------------------------------------------------------------- people / tracking
MAX_PEOPLE = 4              # faces tracked at once
MATCH_DIST = 1.2            # max jump between frames, in face-widths, to keep the same ID
PERSON_TIMEOUT = 2.0        # seconds unseen before a person is dropped (score shows "?")

# ---------------------------------------------------------------- timing (seconds)
FEATURE_EMA_TAU = 0.30      # smoothing of per-frame cues
RISE_TAU = 0.45             # score goes UP fast: one good smile is enough
FALL_TAU = 2.50             # ...and comes down slowly: they don't have to keep smiling
LOST_TAU = 3.0              # face lost: drift back toward 50 %
LOOK_AWAY_WINDOW = 3.0      # look_away = share of this window spent not looking at you
NOD_WINDOW = 2.0
YAWN_HOLD = 1.0
LEAN_REF_WINDOW = 6.0       # lean_in compares face size to this person's last few seconds
BODY_REF_WINDOW = 20.0

# ---------------------------------------------------------------- geometry
PITCH_SIGN = 1              # if pitch goes UP when looking DOWN, set -1
CAMERA_YAW_OFFSET = 0.0     # yaw/pitch (deg) that counts as "looking straight at the camera"
CAMERA_PITCH_OFFSET = 0.0   # laptop webcam above screen: try -8 if you look at the screen
FACING_SIGMA_DEG = 18.0     # head pointed at you
EYE_CONTACT_SIGMA_DEG = 15.0  # where they actually look = head angle + eye angle
EYE_DEG_PER_UNIT = 40.0     # eyeLook blendshape (0..1) -> degrees of eye rotation
GAZE_V_REST = -0.15         # eyeLookUp - eyeLookDown when looking straight ahead
LOOK_DOWN_START_DEG = 20.0
LOOK_DOWN_FULL_DEG = 35.0

# Resting values of the MediaPipe blendshapes (0..1). No neutral-face calibration
# needed: a cue starts counting above its rest value and is full at rest + span.
EXPR_REST = {"smile": 0.05, "cheek": 0.05, "eye_squint": 0.10, "brow_up": 0.10,
             "brow_down": 0.15, "frown": 0.05, "press": 0.15}
EXPR_SPAN = {"smile": 0.40, "cheek": 0.25, "eye_squint": 0.30, "brow_up": 0.30,
             "frown": 0.35, "press": 0.40}

# ---------------------------------------------------------------- default weights
BIAS = -2.7
WEIGHTS = {
    "duchenne_smile": 3.5,   # real smile: mouth + cheeks/eyes
    "social_smile":   1.5,   # any mouth smile still counts
    "eye_contact":    2.0,
    "facing":         1.0,
    "brow_raise":     0.8,
    "nod":            1.2,
    "lean_in":        1.2,   # +1 moving closer, -1 backing away
    "look_away":     -2.5,
    "look_down":     -1.5,
    "head_shake":    -1.5,
    "lip_press":     -1.0,
    "frown":         -1.5,
    "yawn":          -2.5,
    "body_turned":   -1.5,
    "arms_crossed":  -0.5,
}
CUE_NAMES = list(WEIGHTS.keys())

# ---------------------------------------------------------------- output levels
# (threshold, name, short name for the OLED, BGR colour). Checked top to bottom.
LEVELS = [
    (0.80, "ENGAGED",         "ENGAGED", (80, 220, 80)),
    (0.62, "INTERESTED",      "KEEN",    (120, 220, 180)),
    (0.40, "NEUTRAL",         "NEUTRAL", (200, 200, 200)),
    (0.20, "LOSING INTEREST", "LOSING",  (60, 170, 255)),
    (0.00, "WRAP IT UP",      "BYE",     (60, 60, 255)),
]
UNKNOWN = (-1, "?", "?", (150, 150, 150))

# person colours for graphs (BGR), by ID
PERSON_COLOURS = [(247, 195, 79), (77, 183, 255), (200, 104, 186), (129, 199, 132),
                  (146, 98, 240), (118, 241, 255)]

# ---------------------------------------------------------------- outputs
LOG_DIR = "logs"
LOG_HZ = 10                 # rows per second per person in the session CSV
WEB_PORT = 5000
WEB_JPEG_QUALITY = 70
WEB_MAX_FPS = 15
UDP_HZ = 10


def level_for(p):
    """(index, name, short, colour). Index 0 = WRAP IT UP ... 4 = ENGAGED."""
    for i, (thr, name, short, col) in enumerate(LEVELS):
        if p >= thr:
            return len(LEVELS) - 1 - i, name, short, col
    return 0, LEVELS[-1][1], LEVELS[-1][2], LEVELS[-1][3]


def person_colour(pid):
    return PERSON_COLOURS[(pid - 1) % len(PERSON_COLOURS)]


def bgr_hex(c):
    return "#{:02x}{:02x}{:02x}".format(c[2], c[1], c[0])
